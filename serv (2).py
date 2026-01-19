import pygame
import math
import random
import numpy as np
from collections import deque
import asyncio
import websockets
import json

import torch
import torch.nn as nn
from torch.distributions import Categorical

# --- Constants (Synced with cl2.py) ---
SCREEN_WIDTH = 800
SCREEN_HEIGHT = 450
PHYSICS_FPS = 60
PHYSICS_DT = 1.0 / PHYSICS_FPS
PLAYER_RADIUS = 40
PLAYER_ACCELERATION = 5000.0
PLAYER_FRICTION = 8.0
PLAYER_MAX_SPEED = 400.0
PLAYER_START_HP = 100
PLAYER_MAX_HP = 200
WALL_THICKNESS = 10
FIRE_RATE = 60
BULLET_DAMAGE = 1
HEAL_ON_HIT = 1
GAME_DURATION = 60

# Reaction time buffer (Needed to match training)
REACTION_TIME_MS = 100
DELAY_FRAMES = int(REACTION_TIME_MS / 1000 * PHYSICS_FPS)

# Model Constants
HISTORY_FRAMES = 30          # Synced with cl2.py
HISTORY_INTERVAL = 2
AIM_DECISION_INTERVAL = 2
MOVE_DECISION_INTERVAL = 2   # Synced with cl2.py
AIM_ACTIONS = 250
AIM_POWER = 3                # Synced with cl2.py
HIDDEN_SIZE = 512

# Colors
WHITE = (255, 255, 255); BLACK = (0, 0, 0); RED = (255, 70, 70)
GREEN = (70, 255, 70); DARK_GRAY = (40, 40, 40); YELLOW = (255, 255, 0)
WALL_COLOR = (20, 20, 20)

DEVICE = torch.device("cpu") 
print(f"Using device: {DEVICE}")

# --- JSON Encoder Fix ---
class NumpyEncoder(json.JSONEncoder):
    """ Special json encoder for numpy types """
    def default(self, obj):
        if isinstance(obj, np.integer):
            return int(obj)
        elif isinstance(obj, np.floating):
            return float(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        return super(NumpyEncoder, self).default(obj)

# --- Utility Functions ---
def normalize_angle(angle):
    return (angle + math.pi) % (2 * math.pi) - math.pi

def aim_action_to_rotation_speed(action_idx):
    """Convert discrete aim action index to rotation speed"""
    center = (AIM_ACTIONS - 1) / 2.0
    normalized = (action_idx - center) / center  # -1 to 1
    sign = 1 if normalized >= 0 else -1
    scaled = sign * (abs(normalized) ** AIM_POWER)
    max_rotation_per_second = 4 * math.pi  # 720 deg/s
    return scaled * max_rotation_per_second

# --- AI Model (Matches cl2.py architecture) ---
class ActorCritic(nn.Module):
    def __init__(self, state_dim):
        super(ActorCritic, self).__init__()
        
        # Shared Feature Extractor
        self.critic = nn.Sequential(
            nn.Linear(state_dim, HIDDEN_SIZE),
            nn.Tanh(),
            nn.Linear(HIDDEN_SIZE, HIDDEN_SIZE),
            nn.Tanh(),
            nn.Linear(HIDDEN_SIZE, HIDDEN_SIZE),
            nn.Tanh(),
            # Output size is 2: [Value_Aim, Value_Move]
            # FIXED: Changed from 1 to 2 to match checkpoint
            nn.Linear(HIDDEN_SIZE, 2),
        )
        
        self.actor = nn.Sequential(
            nn.Linear(state_dim, HIDDEN_SIZE),
            nn.Tanh(),
            nn.Linear(HIDDEN_SIZE, HIDDEN_SIZE),
            nn.Tanh(),
            nn.Linear(HIDDEN_SIZE, HIDDEN_SIZE),
            nn.Tanh(),
        )

        self.aim_head = nn.Linear(HIDDEN_SIZE, AIM_ACTIONS)
        self.move_forward_back_head = nn.Linear(HIDDEN_SIZE, 3)
        self.move_left_right_head = nn.Linear(HIDDEN_SIZE, 3)

    def get_action_and_value(self, state, action=None):
        hidden = self.actor(state)
        value = self.critic(state)
        
        aim_logits = self.aim_head(hidden)
        aim_dist = Categorical(logits=aim_logits)

        move1_logits = self.move_forward_back_head(hidden)
        move1_dist = Categorical(logits=move1_logits)

        move2_logits = self.move_left_right_head(hidden)
        move2_dist = Categorical(logits=move2_logits)

        if action is None:
            a_aim = aim_dist.sample()
            a_move1 = move1_dist.sample()
            a_move2 = move2_dist.sample()
            action = torch.stack([a_aim, a_move1, a_move2], dim=-1)

        return action, None, None, value

class AIPlayerController:
    def __init__(self, state_dim, model_path, device):
        self.device = device
        self.policy = ActorCritic(state_dim).to(device)
        try:
            self.policy.load_state_dict(torch.load(model_path, map_location=device))
            print(f"Successfully loaded model from {model_path}")
        except Exception as e:
            print(f"ERROR loading model: {e}. AI will not function.")
        self.policy.eval()

    def get_action(self, state):
        with torch.no_grad():
            state_tensor = torch.tensor(state, dtype=torch.float32, device=self.device).unsqueeze(0)
            action, _, _, _ = self.policy.get_action_and_value(state_tensor)
        return action.cpu().numpy()[0]

# --- Game Logic ---
class Player:
    def __init__(self, x, y, angle, color, is_human=False):
        self.x, self.y, self.angle = x, y, angle
        self.vel_x, self.vel_y = 0.0, 0.0
        self.hp = PLAYER_START_HP
        self.color = color
        self.is_human = is_human
        self.shot_counter = 0
        self.alive = True
        self.shots_fired = 0
        self.shots_hit = 0
        self.time_touching_wall = 0
        self.was_touching_wall = False
        
        if not is_human:
            self.last_move_actions = (1, 1)
            self.last_aim_action = (AIM_ACTIONS - 1) // 2
        else:
            self.last_move_actions = {"w": False, "a": False, "s": False, "d": False}
            
        self.total_frames = 0
        self.hit_frames = 0
        
    def reset(self, x, y, angle):
        self.x, self.y, self.angle = x, y, angle
        self.vel_x, self.vel_y = 0.0, 0.0
        self.hp = PLAYER_START_HP
        self.alive = True
        self.shots_fired = 0
        self.shots_hit = 0
        self.time_touching_wall = 0
        self.was_touching_wall = False
        self.total_frames = 0
        self.hit_frames = 0

    def is_colliding_with_walls(self, x, y):
        return (x - PLAYER_RADIUS <= WALL_THICKNESS + 1 or 
                x + PLAYER_RADIUS >= SCREEN_WIDTH - WALL_THICKNESS - 1 or
                y - PLAYER_RADIUS <= WALL_THICKNESS + 1 or 
                y + PLAYER_RADIUS >= SCREEN_HEIGHT - WALL_THICKNESS - 1)

    def is_colliding_with_player(self, other, x, y):
        if not other.alive: return False
        dist_sq = (x - other.x)**2 + (y - other.y)**2
        return dist_sq < (2 * PLAYER_RADIUS)**2

    def update_physics(self, dt, other):
        if not self.alive: 
            self.vel_x, self.vel_y = 0, 0
            return
        
        if self.is_human:
            move_forward = self.last_move_actions.get("w", False)
            move_backward = self.last_move_actions.get("s", False)
            strafe_left = self.last_move_actions.get("a", False)
            strafe_right = self.last_move_actions.get("d", False)
        else:
            move_forward = self.last_move_actions[0] == 0
            move_backward = self.last_move_actions[0] == 2
            strafe_left = self.last_move_actions[1] == 0
            strafe_right = self.last_move_actions[1] == 2
        
        accel_x, accel_y = 0, 0
        if move_forward:
            accel_x += math.cos(self.angle); accel_y += math.sin(self.angle)
        if move_backward:
            accel_x -= math.cos(self.angle); accel_y -= math.sin(self.angle)
        if strafe_left:
            accel_x += math.cos(self.angle - math.pi / 2); accel_y += math.sin(self.angle - math.pi / 2)
        if strafe_right:
            accel_x -= math.cos(self.angle - math.pi / 2); accel_y -= math.sin(self.angle - math.pi / 2)
        
        accel_len = math.sqrt(accel_x**2 + accel_y**2)
        if accel_len > 0:
            accel_x /= accel_len; accel_y /= accel_len

        self.vel_x += accel_x * PLAYER_ACCELERATION * dt
        self.vel_y += accel_y * PLAYER_ACCELERATION * dt
        self.vel_x -= self.vel_x * PLAYER_FRICTION * dt
        self.vel_y -= self.vel_y * PLAYER_FRICTION * dt
        
        speed = math.sqrt(self.vel_x**2 + self.vel_y**2)
        if speed > PLAYER_MAX_SPEED:
            self.vel_x = (self.vel_x / speed) * PLAYER_MAX_SPEED
            self.vel_y = (self.vel_y / speed) * PLAYER_MAX_SPEED

        self.x += self.vel_x * dt
        self.y += self.vel_y * dt

        if other.alive:
            dx, dy = self.x - other.x, self.y - other.y
            dist_sq = dx*dx + dy*dy
            min_dist = 2 * PLAYER_RADIUS
            if dist_sq > 0 and dist_sq < min_dist**2:
                dist = math.sqrt(dist_sq)
                overlap = (min_dist - dist) / 2.0
                self.x += (dx / dist) * overlap
                self.y += (dy / dist) * overlap

        self.x = max(WALL_THICKNESS + PLAYER_RADIUS, min(self.x, SCREEN_WIDTH - WALL_THICKNESS - PLAYER_RADIUS))
        self.y = max(WALL_THICKNESS + PLAYER_RADIUS, min(self.y, SCREEN_HEIGHT - WALL_THICKNESS - PLAYER_RADIUS))
        
        if self.is_colliding_with_walls(self.x, self.y):
             self.time_touching_wall += dt
             self.was_touching_wall = True
        else:
             self.time_touching_wall = 0
             self.was_touching_wall = False
    
    def update_aim_ai(self, dt):
        rotation_speed = aim_action_to_rotation_speed(self.last_aim_action)
        self.angle += rotation_speed * dt
        self.angle %= (2 * math.pi)
    
    def take_damage(self, damage):
        if not self.alive: return
        self.hp = max(0, self.hp - damage)
        if self.hp == 0: self.alive = False

    def heal(self, amount):
        if not self.alive: return
        self.hp = min(PLAYER_MAX_HP, self.hp + amount)

    def get_accuracy(self):
        if self.total_frames == 0: return 0.0
        return self.hit_frames / self.total_frames

class GameState:
    def __init__(self):
        self.p1 = Player(0, 0, 0, WHITE, is_human=True)
        self.p2 = Player(0, 0, 0, RED, is_human=False)
        self.ai_controller = AIPlayerController(16 * HISTORY_FRAMES, "ppo_model.pth", DEVICE)
        self.frame_count = 0
        self.p1_history = deque(maxlen=HISTORY_FRAMES)
        self.p2_history = deque(maxlen=HISTORY_FRAMES)
        
        # --- NEW: Reaction Time Buffer ---
        self.ai_delay_buffer = deque(maxlen=DELAY_FRAMES + 1)
        
        self.game_timer = GAME_DURATION
        self.reset()

    def reset(self):
        self.game_timer = GAME_DURATION
        
        center_x, center_y = SCREEN_WIDTH / 2, SCREEN_HEIGHT / 2
        spawn_area_width, spawn_area_height = SCREEN_WIDTH / 2, SCREEN_HEIGHT / 1.5

        while True:
            x1 = random.uniform(center_x - spawn_area_width / 2, center_x + spawn_area_width / 2)
            y1 = random.uniform(center_y - spawn_area_height / 2, center_y + spawn_area_height / 2)
            x2 = random.uniform(center_x - spawn_area_width / 2, center_x + spawn_area_width / 2)
            y2 = random.uniform(center_y - spawn_area_height / 2, center_y + spawn_area_height / 2)
            if math.hypot(x1 - x2, y1 - y2) > PLAYER_RADIUS * 4: break

        angle1, angle2 = math.atan2(y2 - y1, x2 - x1), math.atan2(y1 - y2, x1 - x2)

        if random.choice([True, False]):
            self.p1.reset(x1, y1, angle1)
            self.p2.reset(x2, y2, angle2)
        else:
            self.p1.reset(x2, y2, angle2)
            self.p2.reset(x1, y1, angle1)
        
        self.frame_count = 0
        self.p1_history.clear(); self.p2_history.clear()
        
        # Initial Obs
        obs1, obs2 = self._get_current_observation(self.p1, self.p2), self._get_current_observation(self.p2, self.p1)
        
        # Fill History Buffers
        for _ in range(HISTORY_FRAMES):
            self.p1_history.append(obs1)
            self.p2_history.append(obs2)
            
        # --- NEW: Fill Delay Buffer ---
        self.ai_delay_buffer.clear()
        initial_obs_with_history = self._get_observation_with_history(self.p2_history)
        for _ in range(DELAY_FRAMES + 1):
            self.ai_delay_buffer.append(initial_obs_with_history)

    def _get_current_observation(self, player, opponent):
        px, py = (player.x / SCREEN_WIDTH) * 2 - 1, (player.y / SCREEN_HEIGHT) * 2 - 1
        ox, oy = (opponent.x / SCREEN_WIDTH) * 2 - 1, (opponent.y / SCREEN_HEIGHT) * 2 - 1
        pvx, pvy = player.vel_x / PLAYER_MAX_SPEED, player.vel_y / PLAYER_MAX_SPEED
        ovx, ovy = opponent.vel_x / PLAYER_MAX_SPEED, opponent.vel_y / PLAYER_MAX_SPEED
        plook_x, plook_y = math.cos(player.angle), math.sin(player.angle)
        olook_x, olook_y = math.cos(opponent.angle), math.sin(opponent.angle)
        angle_to_enemy = math.atan2(opponent.y - player.y, opponent.x - player.x)
        view_angle_to_enemy = normalize_angle(angle_to_enemy - player.angle) / math.pi
        angle_to_player = math.atan2(player.y - opponent.y, player.x - opponent.y)
        enemy_view_angle_to_player = normalize_angle(angle_to_player - opponent.angle) / math.pi
        
        return np.array([
            px, py, ox, oy, pvx, pvy, ovx, ovy,
            plook_x, plook_y, olook_x, olook_y,
            view_angle_to_enemy, enemy_view_angle_to_player,
            player.hp / PLAYER_MAX_HP, opponent.hp / PLAYER_MAX_HP
        ], dtype=np.float32)

    def _get_observation_with_history(self, history_buffer):
        return np.concatenate(list(history_buffer))

    def _check_hitscan(self, shooter, target):
        if not shooter.alive or not target.alive: return False
        dx, dy = target.x - shooter.x, target.y - shooter.y
        shot_dx, shot_dy = math.cos(shooter.angle), math.sin(shooter.angle)
        t = dx * shot_dx + dy * shot_dy
        if t < 0: return False
        closest_x, closest_y = shooter.x + t * shot_dx, shooter.y + t * shot_dy
        dist_sq = (target.x - closest_x)**2 + (target.y - closest_y)**2
        return dist_sq < PLAYER_RADIUS**2

    def update(self):
        # --- NEW: Update Delay Buffer Logic ---
        # 1. Get the current perfect observation for P2
        current_obs_p2 = self._get_observation_with_history(self.p2_history)
        
        # 2. Add to buffer
        self.ai_delay_buffer.append(current_obs_p2)
        
        # 3. Retrieve delayed observation (from 100ms ago)
        delayed_obs_p2 = self.ai_delay_buffer[0]

        if self.frame_count % AIM_DECISION_INTERVAL == 0:
            # Use delayed_obs_p2 instead of current_obs_p2
            action2 = self.ai_controller.get_action(delayed_obs_p2)
            self.p2.last_aim_action = action2[0]
            
        if self.frame_count % MOVE_DECISION_INTERVAL == 0:
            # Use delayed_obs_p2 instead of current_obs_p2
            action2 = self.ai_controller.get_action(delayed_obs_p2)
            self.p2.last_move_actions = (action2[1], action2[2])

        self.p1.update_physics(PHYSICS_DT, self.p2)
        self.p2.update_physics(PHYSICS_DT, self.p1)
        
        if self.frame_count % AIM_DECISION_INTERVAL == 0:
            self.p2.update_aim_ai(PHYSICS_DT * AIM_DECISION_INTERVAL)

        if self.p1.alive: self.p1.total_frames += 1
        if self.p2.alive: self.p2.total_frames += 1

        hit1, hit2 = self._check_hitscan(self.p1, self.p2), self._check_hitscan(self.p2, self.p1)
        
        self.p1.shot_counter += 1
        if self.p1.shot_counter >= PHYSICS_FPS / FIRE_RATE:
            self.p1.shots_fired += 1; self.p1.shot_counter = 0
            if hit1:
                self.p2.take_damage(BULLET_DAMAGE); self.p1.heal(HEAL_ON_HIT)
                self.p1.shots_hit += 1; self.p1.hit_frames += 1
                
        self.p2.shot_counter += 1
        if self.p2.shot_counter >= PHYSICS_FPS / FIRE_RATE:
            self.p2.shots_fired += 1; self.p2.shot_counter = 0
            if hit2:
                self.p1.take_damage(BULLET_DAMAGE); self.p2.heal(HEAL_ON_HIT)
                self.p2.shots_hit += 1; self.p2.hit_frames += 1
        
        self.game_timer -= PHYSICS_DT
        self.frame_count += 1
        
        if self.frame_count % HISTORY_INTERVAL == 0:
            self.p1_history.append(self._get_current_observation(self.p1, self.p2))
            self.p2_history.append(self._get_current_observation(self.p2, self.p1))

        if not self.p1.alive or not self.p2.alive or self.game_timer <= 0:
            self.reset()

    def get_state_for_client(self):
        return {
            "p1": {"x": self.p1.x, "y": self.p1.y, "angle": self.p1.angle, "hp": self.p1.hp, "isAlive": self.p1.alive, "accuracy": self.p1.get_accuracy()},
            "p2": {"x": self.p2.x, "y": self.p2.y, "angle": self.p2.angle, "hp": self.p2.hp, "isAlive": self.p2.alive, "accuracy": self.p2.get_accuracy()},
            "timer": self.game_timer,
        }

# --- Pygame Visualization ---
class PygameVisualizer:
    def __init__(self):
        pygame.init()
        self.screen = pygame.display.set_mode((SCREEN_WIDTH, SCREEN_HEIGHT))
        pygame.display.set_caption("Server State - Synced with cl2.py")
        self.font = pygame.font.SysFont("monospace", 14)

    def draw(self, game_state):
        self.screen.fill(BLACK)
        p1, p2 = game_state.p1, game_state.p2
        
        pygame.draw.rect(self.screen, WALL_COLOR, (0, 0, SCREEN_WIDTH, WALL_THICKNESS))
        pygame.draw.rect(self.screen, WALL_COLOR, (0, SCREEN_HEIGHT - WALL_THICKNESS, SCREEN_WIDTH, WALL_THICKNESS))
        pygame.draw.rect(self.screen, WALL_COLOR, (0, 0, WALL_THICKNESS, SCREEN_HEIGHT))
        pygame.draw.rect(self.screen, WALL_COLOR, (SCREEN_WIDTH - WALL_THICKNESS, 0, WALL_THICKNESS, SCREEN_HEIGHT))

        for p in [p1, p2]:
            if p.alive:
                end_x, end_y = p.x + math.cos(p.angle) * 2000, p.y + math.sin(p.angle) * 2000
                pygame.draw.line(self.screen, p.color, (p.x, p.y), (end_x, end_y), 1)
            pygame.draw.circle(self.screen, p.color, (int(p.x), int(p.y)), PLAYER_RADIUS)
        
        timer_text = self.font.render(f"Time: {int(max(0, game_state.game_timer))}", True, WHITE)
        self.screen.blit(timer_text, (SCREEN_WIDTH // 2 - timer_text.get_width() // 2, 10))
        
        acc1, acc2 = p1.get_accuracy(), p2.get_accuracy()
        acc1_str = f"P1 Acc: {acc1:.1%}" if acc1 > 0 else "P1 Acc: --%"
        acc2_str = f"P2 Acc: {acc2:.1%}" if acc2 > 0 else "P2 Acc: --%"
        acc1_text, acc2_text = self.font.render(acc1_str, True, WHITE), self.font.render(acc2_str, True, WHITE)
        self.screen.blit(acc1_text, (10, SCREEN_HEIGHT - 25))
        self.screen.blit(acc2_text, (SCREEN_WIDTH - acc2_text.get_width() - 10, SCREEN_HEIGHT - 25))
        
        pygame.display.flip()
        for event in pygame.event.get():
            if event.type == pygame.QUIT: return False
        return True

# --- WebSocket Server ---
CLIENTS, GAME = set(), GameState()

async def handler(websocket):
    CLIENTS.add(websocket)
    print(f"Client connected. Total clients: {len(CLIENTS)}")
    try:
        async for message in websocket:
            data = json.loads(message)
            if data['type'] == 'input':
                GAME.p1.last_move_actions, GAME.p1.angle = data['keys'], -data['yaw'] - (math.pi / 2)
    finally:
        CLIENTS.remove(websocket)
        print(f"Client disconnected. Total clients: {len(CLIENTS)}")

async def game_loop():
    visualizer, running = PygameVisualizer(), True
    while running:
        GAME.update()
        if CLIENTS: 
            # Use NumpyEncoder to prevent crash when sending numpy data types
            websockets.broadcast(CLIENTS, json.dumps(GAME.get_state_for_client(), cls=NumpyEncoder))
        running = visualizer.draw(GAME)
        await asyncio.sleep(PHYSICS_DT)
    pygame.quit(); asyncio.get_event_loop().stop()

async def main():
    print("Starting server on ws://localhost:8765")
    print(f"Synced with cl2.py: Screen {SCREEN_WIDTH}x{SCREEN_HEIGHT}, History {HISTORY_FRAMES}, Model {HIDDEN_SIZE}/{AIM_ACTIONS}")
    game_task = asyncio.create_task(game_loop())
    async with websockets.serve(handler, "localhost", 8765):
        await game_task

if __name__ == "__main__":
    try: asyncio.run(main())
    except (KeyboardInterrupt, asyncio.CancelledError): print("Server shutting down.")