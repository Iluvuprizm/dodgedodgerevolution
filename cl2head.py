import pygame
import math
import random
import time
import numpy as np
import os
import glob
import copy
from collections import deque

import torch
import torch.nn as nn
from torch.distributions import Categorical
from torch.utils.tensorboard import SummaryWriter

# --- Constants ---
# Game Constants
SCREEN_WIDTH = 800
SCREEN_HEIGHT = 450
PHYSICS_FPS = 60
PHYSICS_DT = 1.0 / PHYSICS_FPS
PLAYER_RADIUS = 40
PLAYER_ACCELERATION = 5000.0
PLAYER_FRICTION = 8.0
PLAYER_MAX_SPEED = 400.0
PLAYER_START_HP = 100
PLAYER_HP = 200
WALL_THICKNESS = 10
FIRE_RATE = 60
BULLET_DAMAGE = 1
HEAL_ON_HIT = 1
GAME_DURATION = 60

# Reaction time buffer
REACTION_TIME_MS = 100
DELAY_FRAMES = int(REACTION_TIME_MS / 1000 * PHYSICS_FPS)

# PPO & Vectorization Constants
NUM_ENVS = 128
OPPONENT_SLOTS = 4
ENVS_PER_SLOT = NUM_ENVS // OPPONENT_SLOTS

HISTORY_FRAMES = 30
HISTORY_INTERVAL = 2
AIM_DECISION_INTERVAL = 2
MOVE_DECISION_INTERVAL = 2

# Aiming Constants
AIM_ACTIONS = 250
AIM_POWER = 3

# Hyperparameters
HIDDEN_SIZE = 512
LEARNING_RATE = 3e-4
N_STEPS = 4096
BATCH_SIZE = 4096
GAMMA = 0.99
GAE_LAMBDA = 0.95
PPO_EPOCHS = 10
CLIP_EPSILON = 0.2
ENTROPY_COEF = 0.05
VALUE_COEF = 0.5
MAX_GRAD_NORM = 0.5

# League Constants
LEAGUE_DIR = "league_models"
LEAGUE_SAVE_INTERVAL = 25
LEAGUE_MIN_SIZE = 1

# Colors
WHITE = (255, 255, 255)
BLACK = (0, 0, 0)
RED = (255, 70, 70)
BLUE = (70, 70, 255)
GREEN = (70, 255, 70)
DARK_GRAY = (40, 40, 40)
YELLOW = (255, 255, 0)
WALL_COLOR = (20, 20, 20)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {DEVICE}")

# --- Utility Functions ---
def normalize_angle(angle):
    """Normalize angle to be within [-pi, pi]."""
    return (angle + math.pi) % (2 * math.pi) - math.pi

def aim_action_to_rotation_speed(action_idx):
    center = (AIM_ACTIONS - 1) / 2.0
    normalized = (action_idx - center) / center
    sign = 1 if normalized >= 0 else -1
    scaled = sign * (abs(normalized) ** AIM_POWER)
    max_rotation_per_second = 4 * math.pi
    return scaled * max_rotation_per_second

# --- PPO Implementation ---

class RolloutBuffer:
    def __init__(self, n_steps, state_dim, num_envs, device):
        self.n_steps = n_steps
        self.num_envs = num_envs
        self.device = device
        # Rewards/Values/LogProbs are now (N, 2) -> [Aim_Component, Move_Component]
        self.states = torch.zeros((n_steps, num_envs, state_dim), dtype=torch.float32, device=device)
        self.actions = torch.zeros((n_steps, num_envs, 3), dtype=torch.int64, device=device)
        self.log_probs = torch.zeros((n_steps, num_envs, 2), dtype=torch.float32, device=device)
        self.rewards = torch.zeros((n_steps, num_envs, 2), dtype=torch.float32, device=device)
        self.values = torch.zeros((n_steps, num_envs, 2), dtype=torch.float32, device=device)
        self.dones = torch.zeros((n_steps, num_envs), dtype=torch.float32, device=device)
        self.advantages = torch.zeros((n_steps, num_envs, 2), dtype=torch.float32, device=device)
        self.returns = torch.zeros((n_steps, num_envs, 2), dtype=torch.float32, device=device)
        self.step = 0

    def add(self, states, actions, log_probs, rewards, values, dones):
        if self.step >= self.n_steps: return
        self.states[self.step] = torch.tensor(states, dtype=torch.float32, device=self.device)
        self.actions[self.step] = torch.tensor(actions, dtype=torch.int64, device=self.device)
        self.log_probs[self.step] = torch.tensor(log_probs, dtype=torch.float32, device=self.device)
        self.rewards[self.step] = torch.tensor(rewards, dtype=torch.float32, device=self.device)
        self.values[self.step] = torch.tensor(values, dtype=torch.float32, device=self.device)
        self.dones[self.step] = torch.tensor(dones, dtype=torch.float32, device=self.device)
        self.step += 1

    def compute_returns_and_advantages(self, last_values, dones):
        # last_values is (Num_Envs, 2)
        last_gae_lam = torch.zeros((self.num_envs, 2), device=self.device)
        
        # dones needs to be broadcastable to (Num_Envs, 2)
        dones_expanded = dones.unsqueeze(-1).expand(-1, 2) if dones.dim() == 1 else dones
        
        for t in reversed(range(self.n_steps)):
            if t == self.n_steps - 1:
                next_non_terminal = 1.0 - dones_expanded
                next_values = last_values
            else:
                next_done = self.dones[t + 1].unsqueeze(-1).expand(-1, 2)
                next_non_terminal = 1.0 - next_done
                next_values = self.values[t + 1]
            
            delta = self.rewards[t] + GAMMA * next_values * next_non_terminal - self.values[t]
            last_gae_lam = delta + GAMMA * GAE_LAMBDA * next_non_terminal * last_gae_lam
            self.advantages[t] = last_gae_lam
            
        self.returns = self.advantages + self.values

    def get_batches(self):
        states = self.states.view(-1, self.states.shape[-1])
        actions = self.actions.view(-1, self.actions.shape[-1])
        log_probs = self.log_probs.view(-1, 2)
        advantages = self.advantages.view(-1, 2)
        returns = self.returns.view(-1, 2)
        
        indices = np.random.permutation(len(states))
        for start in range(0, len(states), BATCH_SIZE):
            end = start + BATCH_SIZE
            batch_indices = indices[start:end]
            yield (
                states[batch_indices],
                actions[batch_indices],
                log_probs[batch_indices],
                advantages[batch_indices],
                returns[batch_indices],
            )
            
    def reset(self):
        self.step = 0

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

    def get_value(self, state):
        return self.critic(state)

    def get_action_and_value(self, state, action=None):
        hidden = self.actor(state)
        # Value is (Batch, 2) -> [Aim Value, Move Value]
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

        # Separate Log Probs for the two heads
        log_prob_aim = aim_dist.log_prob(action[..., 0])
        
        # Movement log prob is sum of both movement axes
        log_prob_move = move1_dist.log_prob(action[..., 1]) + move2_dist.log_prob(action[..., 2])
        
        # Stack to (Batch, 2)
        log_probs = torch.stack([log_prob_aim, log_prob_move], dim=-1)
        
        entropy = aim_dist.entropy() + move1_dist.entropy() + move2_dist.entropy()

        return action, log_probs, entropy.mean(), value

class PPOAgent:
    def __init__(self, state_dim, device):
        self.device = device
        self.policy = ActorCritic(state_dim).to(device)
        self.optimizer = torch.optim.Adam(self.policy.parameters(), lr=LEARNING_RATE, eps=1e-5)

    def select_actions(self, states):
        with torch.no_grad():
            states_np = np.array(states, dtype=np.float32)
            state_tensor = torch.tensor(states_np, dtype=torch.float32, device=self.device)
            # values is (Batch, 2)
            actions, log_probs, _, values = self.policy.get_action_and_value(state_tensor)
        return actions.cpu().numpy(), log_probs.cpu().numpy(), values.cpu().numpy()

    def update(self, buffer):
        for _ in range(PPO_EPOCHS):
            # batches contain (N, 2) for log_probs, advantages, returns
            for state, action, old_log_prob, advantage, returns in buffer.get_batches():
                _, new_log_prob, entropy, new_value = self.policy.get_action_and_value(state, action)
                
                # new_log_prob and old_log_prob are (Batch, 2) -> [Aim, Move]
                # advantage is (Batch, 2) -> [Aim, Move]
                
                log_ratio = new_log_prob - old_log_prob
                ratio = torch.exp(log_ratio)

                advantage_norm = (advantage - advantage.mean(dim=0)) / (advantage.std(dim=0) + 1e-8)
                
                surr1 = ratio * advantage_norm
                surr2 = torch.clamp(ratio, 1.0 - CLIP_EPSILON, 1.0 + CLIP_EPSILON) * advantage_norm
                
                # We calculate loss for Aim and Move separately and sum them
                # The 'mean' aggregates over the batch dimension
                policy_loss = -torch.min(surr1, surr2).mean() # Sums both heads implicitly or averages? 
                # torch.min returns tensor of shape (Batch, 2). .mean() averages over batch AND heads.
                # To maintain scale we might want .sum(dim=1).mean() but PPO standard is mean.
                
                # Value loss: MSE for Aim Value + MSE for Move Value
                value_loss = 0.5 * ((new_value - returns) ** 2).mean()
                
                entropy_loss = -entropy * ENTROPY_COEF
                loss = policy_loss + value_loss * VALUE_COEF + entropy_loss

                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.policy.parameters(), MAX_GRAD_NORM)
                self.optimizer.step()
        
        return policy_loss.item(), value_loss.item(), entropy.item()

# --- League & Fight Ladder Logic ---
class LeagueManager:
    def __init__(self, agent, device):
        self.agent = agent
        self.device = device
        self.history_files = []
        if not os.path.exists(LEAGUE_DIR):
            os.makedirs(LEAGUE_DIR)
        
        # Load existing history
        self.history_files = sorted(glob.glob(os.path.join(LEAGUE_DIR, "model_*.pth")))
        print(f"League initialized. Found {len(self.history_files)} historical models.")

    def save_checkpoint(self, step):
        filename = os.path.join(LEAGUE_DIR, f"model_{step:09d}.pth")
        torch.save(self.agent.policy.state_dict(), filename)
        self.history_files.append(filename)
        self.history_files.sort()

    def get_opponent_weights(self):
        if len(self.history_files) < LEAGUE_MIN_SIZE or random.random() < 0.25:
            return copy.deepcopy(self.agent.policy.state_dict())
        else:
            path = random.choice(self.history_files)
            try:
                return torch.load(path, map_location=self.device)
            except:
                print(f"Failed to load {path}, using self.")
                return copy.deepcopy(self.agent.policy.state_dict())

# --- Game Logic ---
class Player:
    def __init__(self, x, y, angle, color):
        self.x, self.y, self.angle = x, y, angle
        self.vel_x, self.vel_y = 0.0, 0.0
        self.hp = PLAYER_START_HP
        self.color = color
        self.shot_counter = 0
        self.alive = True
        self.prev_x, self.prev_y, self.prev_angle = x, y, angle
        self.time_touching_wall = 0
        self.was_touching_wall = False
        self.prev_hp = PLAYER_START_HP
        self.last_move_actions = (1, 1)
        self.shots_fired = 0
        self.shots_hit = 0

    def reset_stats(self):
        self.shots_fired = 0
        self.shots_hit = 0
        self.shot_counter = 0

    def store_previous_state(self):
        self.prev_x, self.prev_y, self.prev_angle = self.x, self.y, self.angle

    def is_colliding_with_walls(self, x, y):
        return (x - PLAYER_RADIUS <= WALL_THICKNESS + 1 or 
                x + PLAYER_RADIUS >= SCREEN_WIDTH - WALL_THICKNESS - 1 or
                y - PLAYER_RADIUS <= WALL_THICKNESS + 1 or 
                y + PLAYER_RADIUS >= SCREEN_HEIGHT - WALL_THICKNESS - 1)

    def is_colliding_with_player(self, other, x, y):
        if not other.alive: return False
        dist_sq = (x - other.x)**2 + (y - other.y)**2
        return dist_sq < (2 * PLAYER_RADIUS)**2

    def update_physics(self, dt, move_forward, move_backward, strafe_left, strafe_right, other):
        if not self.alive:
            self.vel_x, self.vel_y = 0, 0
            return
        
        accel_x, accel_y = 0, 0
        if move_forward:
            accel_x += math.cos(self.angle)
            accel_y += math.sin(self.angle)
        if move_backward:
            accel_x -= math.cos(self.angle)
            accel_y -= math.sin(self.angle)
        if strafe_left:
            accel_x += math.cos(self.angle - math.pi / 2)
            accel_y += math.sin(self.angle - math.pi / 2)
        if strafe_right:
            accel_x -= math.cos(self.angle - math.pi / 2)
            accel_y -= math.sin(self.angle - math.pi / 2)
        
        accel_len = math.sqrt(accel_x**2 + accel_y**2)
        if accel_len > 0:
            accel_x /= accel_len
            accel_y /= accel_len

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
            dx = self.x - other.x
            dy = self.y - other.y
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

    def update_aim_ai(self, aim_action, dt):
        rotation_speed = aim_action_to_rotation_speed(aim_action)
        self.angle += rotation_speed * dt
        self.angle %= (2 * math.pi)

    def take_damage(self, damage):
        if not self.alive: return
        self.hp = max(0, self.hp - damage)
        if self.hp == 0: self.alive = False

    def heal(self, amount):
        if not self.alive: return
        self.hp = min(PLAYER_HP, self.hp + amount)

    def draw(self, surface, alpha):
        interp_x = self.x * alpha + self.prev_x * (1.0 - alpha)
        interp_y = self.y * alpha + self.prev_y * (1.0 - alpha)
        angle_diff = normalize_angle(self.angle - self.prev_angle)
        interp_angle = self.prev_angle + angle_diff * alpha

        if self.alive:
            tracer_end_x = interp_x + math.cos(interp_angle) * 2000
            tracer_end_y = interp_y + math.sin(interp_angle) * 2000
            pygame.draw.line(surface, WHITE, (interp_x, interp_y), (tracer_end_x, tracer_end_y), 1)

        pygame.draw.circle(surface, self.color, (int(interp_x), int(interp_y)), PLAYER_RADIUS)
        end_x = interp_x + math.cos(interp_angle) * PLAYER_RADIUS
        end_y = interp_y + math.sin(interp_angle) * PLAYER_RADIUS
        pygame.draw.line(surface, WHITE, (interp_x, interp_y), (end_x, end_y), 3)

    def draw_health_bar(self, surface, font, x, y):
        bar_width, bar_height, bar_y_offset = 50, 8, PLAYER_RADIUS + 10
        bg_rect = pygame.Rect(x - bar_width / 2, y - bar_y_offset, bar_width, bar_height)
        pygame.draw.rect(surface, DARK_GRAY, bg_rect)
        health_percentage = self.hp / PLAYER_HP
        health_color = GREEN if health_percentage > 0.6 else YELLOW if health_percentage > 0.3 else RED
        health_rect = pygame.Rect(x - bar_width / 2, y - bar_y_offset, bar_width * health_percentage, bar_height)
        pygame.draw.rect(surface, health_color, health_rect)
        pygame.draw.rect(surface, BLACK, bg_rect, 1)

        hp_text = font.render(str(int(self.hp)), True, WHITE)
        text_rect = hp_text.get_rect(center=(x, y - bar_y_offset - 8))
        surface.blit(hp_text, text_rect)

class GameEnv:
    def __init__(self, env_id=0, render=False):
        self.env_id = env_id
        self.render_mode = render
        if self.render_mode:
            pygame.init()
            self.screen = pygame.display.set_mode((SCREEN_WIDTH, SCREEN_HEIGHT))
            pygame.display.set_caption(f"League Training - Env {env_id+1}")
            self.clock = pygame.time.Clock()
            self.font = pygame.font.SysFont("monospace", 14)
        
        self.base_state_dim = 16
        self.state_dim = self.base_state_dim * HISTORY_FRAMES
        self.action_dim = 3
        self.frame_count = 0
        
        self.p1_history = deque(maxlen=HISTORY_FRAMES)
        self.p2_history = deque(maxlen=HISTORY_FRAMES)
        
        self.prev_aim_norm_p1 = 0.0
        self.prev_aim_norm_p2 = 0.0

        self.reset()

    def reset(self):
        self.game_timer = GAME_DURATION

        center_x = SCREEN_WIDTH / 2
        center_y = SCREEN_HEIGHT / 2
        spawn_area_width = SCREEN_WIDTH / 2
        spawn_area_height = SCREEN_HEIGHT / 1.5

        while True:
            x1 = random.uniform(center_x - spawn_area_width / 2, center_x + spawn_area_width / 2)
            y1 = random.uniform(center_y - spawn_area_height / 2, center_y + spawn_area_height / 2)
            x2 = random.uniform(center_x - spawn_area_width / 2, center_x + spawn_area_width / 2)
            y2 = random.uniform(center_y - spawn_area_height / 2, center_y + spawn_area_height / 2)
            if math.hypot(x1 - x2, y1 - y2) > PLAYER_RADIUS * 4:
                break

        angle1 = math.atan2(y2 - y1, x2 - x1)
        angle2 = math.atan2(y1 - y2, x1 - x2)

        if random.choice([True, False]):
            self.p1 = Player(x1, y1, angle1, WHITE)
            self.p2 = Player(x2, y2, angle2, RED)
        else:
            self.p1 = Player(x2, y2, angle2, WHITE)
            self.p2 = Player(x1, y1, angle1, RED)

        self.p1.reset_stats()
        self.p2.reset_stats()
        self.frame_count = 0
        
        self.p1_history.clear()
        self.p2_history.clear()
        
        self.prev_aim_norm_p1 = 0.0
        self.prev_aim_norm_p2 = 0.0

        initial_obs_p1 = self._get_current_observation(self.p1, self.p2)
        initial_obs_p2 = self._get_current_observation(self.p2, self.p1)
        
        for _ in range(HISTORY_FRAMES):
            self.p1_history.append(initial_obs_p1)
            self.p2_history.append(initial_obs_p2)
            
        return self._get_observation_with_history(self.p1_history), self._get_observation_with_history(self.p2_history)

    def _get_current_observation(self, player, opponent):
        px = (player.x / SCREEN_WIDTH) * 2 - 1
        py = (player.y / SCREEN_HEIGHT) * 2 - 1
        ox = (opponent.x / SCREEN_WIDTH) * 2 - 1
        oy = (opponent.y / SCREEN_HEIGHT) * 2 - 1
        pvx = player.vel_x / PLAYER_MAX_SPEED
        pvy = player.vel_y / PLAYER_MAX_SPEED
        ovx = opponent.vel_x / PLAYER_MAX_SPEED
        ovy = opponent.vel_y / PLAYER_MAX_SPEED
        plook_x = math.cos(player.angle)
        plook_y = math.sin(player.angle)
        olook_x = math.cos(opponent.angle)
        olook_y = math.sin(opponent.angle)
        angle_to_enemy = math.atan2(opponent.y - player.y, opponent.x - player.x)
        view_angle_to_enemy = normalize_angle(angle_to_enemy - player.angle) / math.pi
        angle_to_player = math.atan2(player.y - opponent.y, player.x - opponent.y)
        enemy_view_angle_to_player = normalize_angle(angle_to_player - opponent.angle) / math.pi
        
        return np.array([
            px, py, ox, oy, pvx, pvy, ovx, ovy,
            plook_x, plook_y, olook_x, olook_y,
            view_angle_to_enemy, enemy_view_angle_to_player,
            player.hp / PLAYER_HP, opponent.hp / PLAYER_HP
        ], dtype=np.float32)

    def _get_observation_with_history(self, history_buffer):
        return np.concatenate(list(history_buffer))
        
    def _calculate_rewards(self, p1, p2, aim1_idx, aim2_idx, p1_got_hit, p2_got_hit):
        # Accumulators for split rewards
        r1_aim, r1_move = 0.0, 0.0
        r2_aim, r2_move = 0.0, 0.0
        
        rewards1_breakdown, rewards2_breakdown = {}, {}

        # 1. Living Punishment -> MOVE (Survival)
        living_punishment = -0.01 * (self.frame_count / (GAME_DURATION * PHYSICS_FPS))
        r1_move += living_punishment
        r2_move += living_punishment
        rewards1_breakdown['1_living'] = living_punishment
        rewards2_breakdown['1_living'] = living_punishment

        # 2. HP Change
        hp_diff_1 = p1.hp - p1.prev_hp
        r1_aim += hp_diff_1 * 0.5
        r1_move += hp_diff_1 * 0.5
        rewards1_breakdown['3_hp_change'] = hp_diff_1

        hp_diff_2 = p2.hp - p2.prev_hp
        r2_aim += hp_diff_2 * 0.5
        r2_move += hp_diff_2 * 0.5
        rewards2_breakdown['3_hp_change'] = hp_diff_2

        # 3. Wall Punishment -> MOVE (Positioning)
        if p1.was_touching_wall:
            wall_punish1 = -0.5 * (1 + p1.time_touching_wall)
            r1_move += wall_punish1
            rewards1_breakdown['4_wall'] = wall_punish1
        if p2.was_touching_wall:
            wall_punish2 = -0.5 * (1 + p2.time_touching_wall)
            r2_move += wall_punish2
            rewards2_breakdown['4_wall'] = wall_punish2

        # 4. Enemy Collision -> MOVE (Spacing)
        if p1.is_colliding_with_player(p2, p1.x, p1.y):
            r1_move -= 0.5
            r2_move -= 0.5
            rewards1_breakdown['5_enemy_touch'] = -0.5
            rewards2_breakdown['5_enemy_touch'] = -0.5
        
        # Angles Calculation
        dist = math.hypot(p1.x - p2.x, p1.y - p2.y)
        angle_p1_to_p2 = math.atan2(p2.y - p1.y, p2.x - p1.x)
        p1_view_angle_to_p2 = normalize_angle(angle_p1_to_p2 - p1.angle)
        angle_p2_to_p1 = math.atan2(p1.y - p2.y, p1.x - p2.x)
        p2_view_angle_to_p1 = normalize_angle(angle_p2_to_p1 - p2.angle)
        
        # 5. Bad Angle -> AIM (Orientation)
        if abs(p1_view_angle_to_p2) > math.radians(120):
            r1_aim -= 30
            rewards1_breakdown['6_bad_angle'] = -20
        if abs(p2_view_angle_to_p1) > math.radians(120):
            r2_aim -= 30
            rewards2_breakdown['6_bad_angle'] = -20
            
        half_angle_p2 = math.asin(PLAYER_RADIUS / dist) if dist > PLAYER_RADIUS else math.pi / 2
        miss_by_p1 = max(0, abs(p1_view_angle_to_p2) - half_angle_p2)
        
        half_angle_p1 = math.asin(PLAYER_RADIUS / dist) if dist > PLAYER_RADIUS else math.pi / 2
        miss_by_p2 = max(0, abs(p2_view_angle_to_p1) - half_angle_p1)

        # Reward for Direct Aim
        if miss_by_p1 == 0:
            r1_aim += 1.0
            rewards1_breakdown['9_aim_lock'] = 1.0

        if miss_by_p2 == 0:
            r2_aim += 1.0
            rewards2_breakdown['9_aim_lock'] = 1.0

        # DODGE FAILURE PUNISHMENT
        if p1_got_hit:
            r1_move -= 1.0
            rewards1_breakdown['10_got_hit'] = -1.0
        
        if p2_got_hit:
            r2_move -= 1.0
            rewards2_breakdown['10_got_hit'] = -1.0
        
        # --- NEW REWARD LOGIC START ---
        # 6. Enemy Missed Me -> MOVE (Dodge success)
        # Using Cubic function to punish small dodges and reward flanks
        if miss_by_p2 > 0:
            # Normalize by PI/2 (90 degrees). 
            # If enemy misses by 90 deg, ratio is 1.0 -> Reward is 5.0
            # If enemy misses by 45 deg, ratio is 0.5 -> Reward is 5.0 * 0.125 = 0.625
            ratio = miss_by_p2 / (math.pi / 2)
            enemy_miss_reward_p1 = 10.0 * (ratio ** 2)
            r1_move += enemy_miss_reward_p1
            rewards1_breakdown['7_enemy_miss'] = enemy_miss_reward_p1
        
        # 7. I Missed Enemy -> AIM (Aim failure)
        # Keep this exponential to punish even small misses harshly? 
        # Or make it linear. Let's keep it consistent with the previous logic for now.
        if miss_by_p1 > 0:
            own_miss_punish_p1 = -5 * (1 - math.exp(-miss_by_p1))
            r1_aim += own_miss_punish_p1
            rewards1_breakdown['8_own_miss'] = own_miss_punish_p1
            
        # P2 Dodge Reward (The Mirror)
        if miss_by_p1 > 0:
            ratio = miss_by_p1 / (math.pi / 2)
            enemy_miss_reward_p2 = 10.0 * (ratio ** 2)
            r2_move += enemy_miss_reward_p2
            rewards2_breakdown['7_enemy_miss'] = enemy_miss_reward_p2
            
        if miss_by_p2 > 0:
            own_miss_punish_p2 = -5 * (1 - math.exp(-miss_by_p2))
            r2_aim += own_miss_punish_p2
            rewards2_breakdown['8_own_miss'] = own_miss_punish_p2
        # --- NEW REWARD LOGIC END ---
            
        # 8. ENERGY TAX
        center = (AIM_ACTIONS - 1) / 2.0
        
        # Player 1 Tax
        current_aim_norm_p1 = (aim1_idx - center) / center
        delta_p1 = abs(current_aim_norm_p1 - self.prev_aim_norm_p1)
        ratio_p1 = delta_p1 / 2.0
        penalty_p1 = math.sqrt(ratio_p1 + 1e-6) * 2
        r1_aim -= penalty_p1
        rewards1_breakdown['4_energy_tax'] = -penalty_p1
        self.prev_aim_norm_p1 = current_aim_norm_p1
        
        # Player 2 Tax
        current_aim_norm_p2 = (aim2_idx - center) / center
        delta_p2 = abs(current_aim_norm_p2 - self.prev_aim_norm_p2)
        ratio_p2 = delta_p2 / 2.0
        penalty_p2 = math.sqrt(ratio_p2 + 1e-6) * 2
        r2_aim -= penalty_p2
        rewards2_breakdown['4_energy_tax'] = -penalty_p2
        self.prev_aim_norm_p2 = current_aim_norm_p2

        return np.array([r1_aim, r1_move]), np.array([r2_aim, r2_move]), rewards1_breakdown, rewards2_breakdown

    def _check_hitscan_no_damage(self, shooter, target):
        if not shooter.alive or not target.alive: 
            return False
        dx, dy = target.x - shooter.x, target.y - shooter.y
        shot_dx, shot_dy = math.cos(shooter.angle), math.sin(shooter.angle)
        t = dx * shot_dx + dy * shot_dy
        if t < 0: 
            return False
        closest_x = shooter.x + t * shot_dx
        closest_y = shooter.y + t * shot_dy
        dist_sq = (target.x - closest_x)**2 + (target.y - closest_y)**2
        return dist_sq < PLAYER_RADIUS**2
        
    def step(self, action1, action2):
        p1, p2 = self.p1, self.p2
        
        aim1, move1_1, move1_2 = int(action1[0]), int(action1[1]), int(action1[2])
        aim2, move2_1, move2_2 = int(action2[0]), int(action2[1]), int(action2[2])

        p1.prev_hp, p2.prev_hp = p1.hp, p2.hp
        
        if self.frame_count % AIM_DECISION_INTERVAL == 0:
            p1.update_aim_ai(aim1, PHYSICS_DT * AIM_DECISION_INTERVAL)
            p2.update_aim_ai(aim2, PHYSICS_DT * AIM_DECISION_INTERVAL)
        
        if self.frame_count % MOVE_DECISION_INTERVAL == 0:
            p1.last_move_actions = (move1_1, move1_2)
            p2.last_move_actions = (move2_1, move2_2)

        move1_f, move1_b = p1.last_move_actions[0] == 0, p1.last_move_actions[0] == 2
        move1_l, move1_r = p1.last_move_actions[1] == 0, p1.last_move_actions[1] == 2
        
        move2_f, move2_b = p2.last_move_actions[0] == 0, p2.last_move_actions[0] == 2
        move2_l, move2_r = p2.last_move_actions[1] == 0, p2.last_move_actions[1] == 2

        p1.update_physics(PHYSICS_DT, move1_f, move1_b, move1_l, move1_r, p2)
        p2.update_physics(PHYSICS_DT, move2_f, move2_b, move2_l, move2_r, p1)

        hit1 = self._check_hitscan_no_damage(p1, p2)
        hit2 = self._check_hitscan_no_damage(p2, p1)

        p1_got_hit = False
        p2_got_hit = False
        
        p1.shot_counter += 1
        if p1.shot_counter >= PHYSICS_FPS / FIRE_RATE:
            p1.shots_fired += 1
            p1.shot_counter = 0
            if hit1:
                p2.take_damage(BULLET_DAMAGE)
                p1.heal(HEAL_ON_HIT)
                p1.shots_hit += 1
                p2_got_hit = True # Hit Detected
                
        p2.shot_counter += 1
        if p2.shot_counter >= PHYSICS_FPS / FIRE_RATE:
            p2.shots_fired += 1
            p2.shot_counter = 0
            if hit2:
                p1.take_damage(BULLET_DAMAGE)
                p2.heal(HEAL_ON_HIT)
                p2.shots_hit += 1
                p1_got_hit = True # Hit Detected
        
        self.game_timer -= PHYSICS_DT
        self.frame_count += 1
        
        if self.frame_count % HISTORY_INTERVAL == 0:
            self.p1_history.append(self._get_current_observation(p1, p2))
            self.p2_history.append(self._get_current_observation(p2, p1))

        # Returns numpy arrays [r_aim, r_move]
        # --- Pass aim1 and aim2 indices ---
        r1, r2, r1_break, r2_break = self._calculate_rewards(p1, p2, aim1, aim2, p1_got_hit, p2_got_hit)
        # ----------------------------------
        
        done = not p1.alive or not p2.alive or self.game_timer <= 0
        
        if done:
            win_loss_r1 = 0.0
            win_loss_r2 = 0.0
            
            if p1.alive and not p2.alive: 
                win_loss_r1, win_loss_r2 = 50.0, -50.0
            elif not p1.alive and p2.alive: 
                win_loss_r1, win_loss_r2 = -50.0, 50.0
            else: 
                win_loss_r1, win_loss_r2 = -25.0, -25.0
            
            # Split terminal reward evenly between aim and move
            # Killing is result of good aim, Surviving is result of good move.
            # Dying is result of bad move, Failing to kill is result of bad aim.
            # To ensure both heads care about the outcome, we split it.
            r1[0] += win_loss_r1 * 0.5 # Aim
            r1[1] += win_loss_r1 * 0.5 # Move
            r2[0] += win_loss_r2 * 0.5
            r2[1] += win_loss_r2 * 0.5

            r1_break['2_win_loss'] = win_loss_r1
            r2_break['2_win_loss'] = win_loss_r2

        obs1 = self._get_observation_with_history(self.p1_history)
        obs2 = self._get_observation_with_history(self.p2_history)
        info = {'rewards1': r1_break, 'rewards2': r2_break}

        return (obs1, obs2), (r1, r2), done, info

    def render(self, info=None, opponent_type="Self"):
        if not self.render_mode: return True
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                return False

        self.screen.fill(BLACK)
        
        pygame.draw.rect(self.screen, WALL_COLOR, (0, 0, SCREEN_WIDTH, WALL_THICKNESS))
        pygame.draw.rect(self.screen, WALL_COLOR, (0, SCREEN_HEIGHT - WALL_THICKNESS, SCREEN_WIDTH, WALL_THICKNESS))
        pygame.draw.rect(self.screen, WALL_COLOR, (0, 0, WALL_THICKNESS, SCREEN_HEIGHT))
        pygame.draw.rect(self.screen, WALL_COLOR, (SCREEN_WIDTH - WALL_THICKNESS, 0, WALL_THICKNESS, SCREEN_HEIGHT))
        
        self.p1.store_previous_state()
        self.p2.store_previous_state()
        self.p1.draw(self.screen, 1.0)
        self.p2.draw(self.screen, 1.0)
        self.p1.draw_health_bar(self.screen, self.font, self.p1.x, self.p1.y)
        self.p2.draw_health_bar(self.screen, self.font, self.p2.x, self.p2.y)
        
        timer_text = self.font.render(f"Time: {int(max(0, self.game_timer))}", True, WHITE)
        self.screen.blit(timer_text, (SCREEN_WIDTH // 2 - timer_text.get_width() // 2, 10))

        opp_text = self.font.render(f"Opponent: {opponent_type}", True, YELLOW)
        self.screen.blit(opp_text, (SCREEN_WIDTH // 2 - opp_text.get_width() // 2, 30))

        acc1 = self.p1.shots_hit / self.p1.shots_fired if self.p1.shots_fired > 0 else 0
        acc1_str = f"P1 Acc: {acc1:.0%} ({self.p1.shots_hit}/{self.p1.shots_fired})"
        acc1_text = self.font.render(acc1_str, True, WHITE)
        self.screen.blit(acc1_text, (10, SCREEN_HEIGHT - 25))

        acc2 = self.p2.shots_hit / self.p2.shots_fired if self.p2.shots_fired > 0 else 0
        acc2_str = f"P2 Acc: {acc2:.0%} ({self.p2.shots_hit}/{self.p2.shots_fired})"
        acc2_text = self.font.render(acc2_str, True, WHITE)
        self.screen.blit(acc2_text, (SCREEN_WIDTH - acc2_text.get_width() - 10, SCREEN_HEIGHT - 25))

        if info:
            self._render_reward_breakdown(info['rewards1'], "Player 1 (Agent)", 10)
            self._render_reward_breakdown(info['rewards2'], f"Player 2 ({opponent_type})", SCREEN_WIDTH - 200)

        pygame.display.flip()
        self.clock.tick(PHYSICS_FPS)
        return True
    
    def _render_reward_breakdown(self, rewards, title, x_pos):
        y_pos = 30
        title_text = self.font.render(title, True, WHITE)
        self.screen.blit(title_text, (x_pos, y_pos))
        y_pos += 20
        total_reward = 0
        
        reward_map = {
            '1_living': "1. Living", '2_win_loss': "2. Win/Loss", '3_hp_change': "3. HP Change",
            '4_wall': "4. Wall Touch", '5_enemy_touch': "5. Enemy Touch", '6_bad_angle': "6. Bad Angle",
            '7_enemy_miss': "7. Enemy Miss", '8_own_miss': "8. Own Miss", '9_aim_lock': "9. Aim Lock",
            '10_got_hit': "10. Got Hit"
        }

        for key, value in sorted(rewards.items()):
            if value != 0:
                name = reward_map.get(key, key)
                text = self.font.render(f"{name}: {value:.4f}", True, GREEN if value > 0 else RED)
                self.screen.blit(text, (x_pos, y_pos))
                y_pos += 15
                total_reward += value
        
        total_text = self.font.render(f"Total: {total_reward:.4f}", True, WHITE)
        self.screen.blit(total_text, (x_pos, y_pos))

    def close(self):
        if self.render_mode:
            pygame.quit()

def main():
    writer = SummaryWriter()
    
    envs = [GameEnv(env_id=i, render=(i == 0)) for i in range(NUM_ENVS)]
    state_dim = envs[0].state_dim
    
    agent = PPOAgent(state_dim, DEVICE)
    league = LeagueManager(agent, DEVICE)
    
    # Initialize Opponent Pool
    opponent_pool = [PPOAgent(state_dim, DEVICE) for _ in range(OPPONENT_SLOTS)]
    opponent_types = ["Self"] * OPPONENT_SLOTS
    
    try:
        agent.policy.load_state_dict(torch.load("ppo_model.pth", map_location=DEVICE))
        print("Loaded existing model from ppo_model.pth")
    except (FileNotFoundError, RuntimeError):
        print("Could not load existing model, starting from scratch.")
    
    buffer = RolloutBuffer(N_STEPS, state_dim, NUM_ENVS, DEVICE)
    episode_accuracies = []

    global_step = 0
    
    obs1_buffers = [deque(maxlen=DELAY_FRAMES + 1) for _ in range(NUM_ENVS)]
    obs2_buffers = [deque(maxlen=DELAY_FRAMES + 1) for _ in range(NUM_ENVS)]

    initial_obs1_list = []
    initial_obs2_list = []
    for i, env in enumerate(envs):
        obs1, obs2 = env.reset()
        for _ in range(DELAY_FRAMES + 1):
            obs1_buffers[i].append(obs1)
            obs2_buffers[i].append(obs2)
        initial_obs1_list.append(obs1_buffers[i][0])
        initial_obs2_list.append(obs2_buffers[i][0])

    obs1_list = initial_obs1_list
    obs2_list = initial_obs2_list
    dones = [False] * NUM_ENVS
    
    print("--- Starting League Training with Dual-Head Rewards ---")
    
    update_idx = 0
    while True:
        update_idx += 1
        
        # --- League Logic ---
        opponent_pool[0].policy.load_state_dict(agent.policy.state_dict())
        opponent_pool[0].policy.eval()
        opponent_types[0] = "Current Self"

        for i in range(1, OPPONENT_SLOTS):
            w = league.get_opponent_weights()
            opponent_pool[i].policy.load_state_dict(w)
            opponent_pool[i].policy.eval()
            opponent_types[i] = "Historical" if len(league.history_files) > 0 else "Self (Copy)"
            
        if update_idx % 5 == 0:
            print(f"Update {update_idx} Opponents: {opponent_types}")

        for step in range(N_STEPS):
            global_step += 1
            
            # 1. Agent acts
            actions1, log_probs1, values1 = agent.select_actions(obs1_list)
            
            # 2. Opponents act
            actions2_combined = []
            obs2_array = np.array(obs2_list)
            for slot_i in range(OPPONENT_SLOTS):
                start_idx = slot_i * ENVS_PER_SLOT
                end_idx = start_idx + ENVS_PER_SLOT
                obs_batch = obs2_array[start_idx:end_idx]
                actions_batch, _, _ = opponent_pool[slot_i].select_actions(obs_batch)
                actions2_combined.append(actions_batch)
            actions2 = np.concatenate(actions2_combined, axis=0)
            
            next_obs1_list = []
            next_obs2_list = []
            rewards1_list = []
            new_dones = []
            info_list = []
            
            for i, env in enumerate(envs):
                (next_obs1_raw, next_obs2_raw), (reward1, _), done, info = env.step(actions1[i], actions2[i])
                
                obs1_buffers[i].append(next_obs1_raw)
                obs2_buffers[i].append(next_obs2_raw)
                
                next_obs1_list.append(obs1_buffers[i][0])
                next_obs2_list.append(obs2_buffers[i][0])
                
                rewards1_list.append(reward1) # reward1 is now [Aim, Move]
                new_dones.append(done)
                info_list.append(info)
                
                if done:
                    p1_acc = env.p1.shots_hit / env.p1.shots_fired if env.p1.shots_fired > 0 else 0
                    episode_accuracies.append(p1_acc)

                    obs1_reset, obs2_reset = env.reset()
                    obs1_buffers[i].clear()
                    obs2_buffers[i].clear()
                    for _ in range(DELAY_FRAMES + 1):
                        obs1_buffers[i].append(obs1_reset)
                        obs2_buffers[i].append(obs2_reset)
                    next_obs1_list[i] = obs1_buffers[i][0]
                    next_obs2_list[i] = obs2_buffers[i][0]

            np_obs1 = np.array(obs1_list)
            np_rewards1 = np.array(rewards1_list) # Shape (Batch, 2)
            np_new_dones = np.array(new_dones)
            
            buffer.add(np_obs1, actions1, log_probs1, np_rewards1, values1, np_new_dones)
            
            obs1_list, obs2_list = next_obs1_list, next_obs2_list
            dones = new_dones
            
            if not envs[0].render(info_list[0], opponent_type=opponent_types[0]):
                for env in envs: env.close()
                writer.close()
                return

        # PPO Update
        with torch.no_grad():
            obs1_array = np.array(obs1_list)
            # Returns (Batch, 2)
            _, _, _, next_values = agent.policy.get_action_and_value(torch.tensor(obs1_array, dtype=torch.float32, device=DEVICE))
            next_values = next_values.cpu().numpy()
            
        buffer.compute_returns_and_advantages(torch.tensor(next_values, device=DEVICE), torch.tensor(dones, dtype=torch.float32, device=DEVICE))
        
        # --- CHANGED: Split Reward Calculation ---
        # buffer.rewards shape is (N_STEPS, NUM_ENVS, 2)
        # We calculate the mean over steps (dim 0) and envs (dim 1) to get the average reward per step.
        mean_rewards = buffer.rewards.mean(dim=(0, 1)) 
        avg_aim = mean_rewards[0].item()
        avg_dodge = mean_rewards[1].item()
        avg_total = avg_aim + avg_dodge
        # ----------------------------------------

        policy_loss, value_loss, entropy = agent.update(buffer)
        buffer.reset()
        
        if update_idx % LEAGUE_SAVE_INTERVAL == 0:
            league.save_checkpoint(update_idx)
            print(f">>> League Updated: Saved model_{update_idx}.pth")
        
        writer.add_scalar("Loss/Policy_Loss", policy_loss, update_idx)
        writer.add_scalar("Loss/Value_Loss", value_loss, update_idx)
        
        # --- CHANGED: Log separated metrics ---
        writer.add_scalar("Metrics/Reward_Total", avg_total, update_idx)
        writer.add_scalar("Metrics/Reward_Aim", avg_aim, update_idx)
        writer.add_scalar("Metrics/Reward_Dodge", avg_dodge, update_idx)
        # --------------------------------------
        
        if episode_accuracies:
            avg_accuracy = sum(episode_accuracies) / len(episode_accuracies)
            writer.add_scalar("Metrics/Average_Accuracy", avg_accuracy, update_idx)
            # --- CHANGED: Detailed Print ---
            print(f"Update {update_idx} | Total: {avg_total:.2f} [Aim: {avg_aim:.2f}, Dodge: {avg_dodge:.2f}] | Acc: {avg_accuracy:.1%} | Ent: {entropy:.3f}")
            episode_accuracies = []
        else:
            # --- CHANGED: Detailed Print ---
            print(f"Update {update_idx} | Total: {avg_total:.2f} [Aim: {avg_aim:.2f}, Dodge: {avg_dodge:.2f}] | Ent: {entropy:.3f}")
        
        torch.save(agent.policy.state_dict(), "ppo_model.pth")
        
if __name__ == "__main__":
    main()