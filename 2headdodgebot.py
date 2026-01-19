import pygame
import math
import random
import time
import numpy as np
import os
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

# PPO Constants
NUM_ENVS = 64          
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
N_STEPS = 2048          
BATCH_SIZE = 4096       
GAMMA = 0.99
GAE_LAMBDA = 0.95
PPO_EPOCHS = 10
CLIP_EPSILON = 0.2
ENTROPY_COEF = 0.05
VALUE_COEF = 0.5
MAX_GRAD_NORM = 0.5

# Behavioral Cloning (BC) Constants
BC_COEFFICIENT = 1.0  # How strongly to force the agent to mimic the randomizer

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

# --- MOVEMENT PROFILES ---
MOVEMENT_PROFILES = {
    "shorts": {
        "bias": 20, "duration": 1.5,
        "movements": {
            "w": {"weight": 0, "mean": 0.0, "min": 0.0, "max": 0.0},
            "wd": {"weight": 10, "mean": 0.1, "min": 0.05, "max": 0.1},
            "d": {"weight": 50, "mean": 0.1, "min": 0.05, "max": 0.2},
            "sd": {"weight": 5, "mean": 0.1, "min": 0.05, "max": 0.1},
            "s": {"weight": 0, "mean": 0.0, "min": 0.0, "max": 0.0},
            "sa": {"weight": 5, "mean": 0.15, "min": 0.05, "max": 0.1},
            "a": {"weight": 50, "mean": 0.1, "min": 0.05, "max": 0.2},
            "wa": {"weight": 10, "mean": 0.1, "min": 0.05, "max": 0.1}
        }
    },
    "sant": {
        "bias": 20, "duration": 3.0,
        "movements": {
            "w": {"weight": 0, "mean": 0.0, "min": 0.0, "max": 0.0},
            "wd": {"weight": 10, "mean": 0.1, "min": 0.05, "max": 0.1},
            "d": {"weight": 50, "mean": 0.3, "min": 0.05, "max": 0.7},
            "sd": {"weight": 5, "mean": 0.1, "min": 0.05, "max": 0.1},
            "s": {"weight": 0, "mean": 0.0, "min": 0.0, "max": 0.0},
            "sa": {"weight": 5, "mean": 0.1, "min": 0.05, "max": 0.1},
            "a": {"weight": 50, "mean": 0.3, "min": 0.05, "max": 0.7},
            "wa": {"weight": 10, "mean": 0.1, "min": 0.05, "max": 0.1}
        }
    },
    "markus": {
        "bias": 20, "duration": 2.0,
        "movements": {
            "w": {"weight": 0, "mean": 0.0, "min": 0.0, "max": 0.0},
            "wd": {"weight": 30, "mean": 0.2, "min": 0.05, "max": 0.2},
            "d": {"weight": 50, "mean": 0.1, "min": 0.05, "max": 0.15},
            "sd": {"weight": 10, "mean": 0.076, "min": 0.05, "max": 0.1},
            "s": {"weight": 0, "mean": 0.0, "min": 0.0, "max": 0.0},
            "sa": {"weight": 10, "mean": 0.076, "min": 0.05, "max": 0.1},
            "a": {"weight": 50, "mean": 0.1, "min": 0.05, "max": 0.15},
            "wa": {"weight": 30, "mean": 0.2, "min": 0.05, "max": 0.2}
        }
    },
    "circles": {
        "bias": 10, "duration": 1.0,
        "movements": {
            "w": {"weight": 0, "mean": 0.0, "min": 0.0, "max": 0.0},
            "wd": {"weight": 50, "mean": 0.1, "min": 0.05, "max": 0.15},
            "d": {"weight": 50, "mean": 0.1, "min": 0.05, "max": 0.15},
            "sd": {"weight": 15, "mean": 0.1, "min": 0.05, "max": 0.15},
            "s": {"weight": 0, "mean": 0.0, "min": 0.0, "max": 0.0},
            "sa": {"weight": 15, "mean": 0.1, "min": 0.05, "max": 0.15},
            "a": {"weight": 50, "mean": 0.1, "min": 0.05, "max": 0.15},
            "wa": {"weight": 50, "mean": 0.1, "min": 0.05, "max": 0.15}
        }
    },
    "dieuz": {
        "bias": 10, "duration": 1.0,
        "movements": {
            "w": {"weight": 0, "mean": 0.0, "min": 0.0, "max": 0.0},
            "wd": {"weight": 20, "mean": 0.1, "min": 0.05, "max": 0.15},
            "d": {"weight": 50, "mean": 0.1, "min": 0.05, "max": 0.3},
            "sd": {"weight": 20, "mean": 0.1, "min": 0.05, "max": 0.15},
            "s": {"weight": 0, "mean": 0.0, "min": 0.0, "max": 0.0},
            "sa": {"weight": 20, "mean": 0.1, "min": 0.05, "max": 0.15},
            "a": {"weight": 50, "mean": 0.1, "min": 0.05, "max": 0.3},
            "wa": {"weight": 20, "mean": 0.1, "min": 0.05, "max": 0.15}
        }
    }
}

# --- Utility Functions ---
def normalize_angle(angle):
    return (angle + math.pi) % (2 * math.pi) - math.pi

def aim_action_to_rotation_speed(action_idx):
    center = (AIM_ACTIONS - 1) / 2.0
    normalized = (action_idx - center) / center
    sign = 1 if normalized >= 0 else -1
    scaled = sign * (abs(normalized) ** AIM_POWER)
    max_rotation_per_second = 4 * math.pi
    return scaled * max_rotation_per_second

# --- Randomizer Bot Logic ---
class MovementRandomizerBot:
    def __init__(self):
        self.profiles = MOVEMENT_PROFILES
        self.current_profile_name = "shorts" 
        self.profile_timer = 0
        self.move_timer = 0
        self.current_keys = "" 
        self.pick_new_profile()
        self.pick_new_move()
    
    def pick_new_profile(self):
        names = list(self.profiles.keys())
        weights = [self.profiles[n].get('bias', 10) for n in names]
        self.current_profile_name = random.choices(names, weights=weights, k=1)[0]
        data = self.profiles[self.current_profile_name]
        mean = data.get('duration', 5.0)
        self.profile_timer = max(0.5, random.gauss(mean, mean * 0.2))

    def pick_new_move(self):
        data = self.profiles[self.current_profile_name]['movements']
        keys = list(data.keys())
        weights = [data[k]['weight'] for k in keys]
        
        if sum(weights) == 0: weights = [1] * len(weights)
        
        self.current_keys = random.choices(keys, weights=weights, k=1)[0]
        
        move_data = data[self.current_keys]
        mean = move_data['mean']
        if mean <= 0: 
            self.move_timer = 0.01
        else:
            std_dev = mean / 4
            dur = random.gauss(mean, std_dev)
            self.move_timer = max(move_data['min'], min(move_data['max'], dur))

    def update(self, dt):
        self.profile_timer -= dt
        self.move_timer -= dt
        
        if self.profile_timer <= 0:
            self.pick_new_profile()
            self.pick_new_move() 
        elif self.move_timer <= 0:
            self.pick_new_move()
            
    def get_movement_flags(self):
        fwd = 'w' in self.current_keys
        back = 's' in self.current_keys
        left = 'a' in self.current_keys
        right = 'd' in self.current_keys
        return fwd, back, left, right

# --- PPO Implementation with Dual Heads ---

class RolloutBuffer:
    def __init__(self, n_steps, state_dim, num_envs, device):
        self.n_steps = n_steps
        self.num_envs = num_envs
        self.device = device
        # All Value/Reward related tensors are now (N, 2)
        self.states = torch.zeros((n_steps, num_envs, state_dim), dtype=torch.float32, device=device)
        self.actions = torch.zeros((n_steps, num_envs, 3), dtype=torch.int64, device=device)
        self.log_probs = torch.zeros((n_steps, num_envs, 2), dtype=torch.float32, device=device)
        self.rewards = torch.zeros((n_steps, num_envs, 2), dtype=torch.float32, device=device)
        self.values = torch.zeros((n_steps, num_envs, 2), dtype=torch.float32, device=device)
        self.dones = torch.zeros((n_steps, num_envs), dtype=torch.float32, device=device)
        self.advantages = torch.zeros((n_steps, num_envs, 2), dtype=torch.float32, device=device)
        self.returns = torch.zeros((n_steps, num_envs, 2), dtype=torch.float32, device=device)
        self.expert_actions = torch.zeros((n_steps, num_envs, 2), dtype=torch.int64, device=device)
        self.step = 0

    def add(self, states, actions, log_probs, rewards, values, dones, expert_actions):
        if self.step >= self.n_steps: return
        self.states[self.step] = torch.tensor(states, dtype=torch.float32, device=self.device)
        self.actions[self.step] = torch.tensor(actions, dtype=torch.int64, device=self.device)
        self.log_probs[self.step] = torch.tensor(log_probs, dtype=torch.float32, device=self.device)
        self.rewards[self.step] = torch.tensor(rewards, dtype=torch.float32, device=self.device)
        self.values[self.step] = torch.tensor(values, dtype=torch.float32, device=self.device)
        self.dones[self.step] = torch.tensor(dones, dtype=torch.float32, device=self.device)
        self.expert_actions[self.step] = torch.tensor(expert_actions, dtype=torch.int64, device=self.device)
        self.step += 1

    def compute_returns_and_advantages(self, last_values, dones):
        last_gae_lam = torch.zeros((self.num_envs, 2), device=self.device)
        
        # Expand dones to (Num_Envs, 2)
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
        expert_actions = self.expert_actions.view(-1, self.expert_actions.shape[-1])
        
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
                expert_actions[batch_indices]
            )
            
    def reset(self):
        self.step = 0

class ActorCritic(nn.Module):
    def __init__(self, state_dim):
        super(ActorCritic, self).__init__()
        
        self.critic = nn.Sequential(
            nn.Linear(state_dim, HIDDEN_SIZE),
            nn.Tanh(),
            nn.Linear(HIDDEN_SIZE, HIDDEN_SIZE),
            nn.Tanh(),
            nn.Linear(HIDDEN_SIZE, HIDDEN_SIZE),
            nn.Tanh(),
            nn.Linear(HIDDEN_SIZE, 2), # Output: [Aim_Value, Move_Value]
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

        # Split Log Probs: [Aim_LogProb, Move_LogProb]
        log_prob_aim = aim_dist.log_prob(action[..., 0])
        log_prob_move = move1_dist.log_prob(action[..., 1]) + move2_dist.log_prob(action[..., 2])
        log_probs = torch.stack([log_prob_aim, log_prob_move], dim=-1)
        
        entropy = aim_dist.entropy() + move1_dist.entropy() + move2_dist.entropy()

        return action, log_probs, entropy.mean(), value

class PPOAgent:
    def __init__(self, state_dim, device):
        self.device = device
        self.policy = ActorCritic(state_dim).to(device)
        self.optimizer = torch.optim.Adam(self.policy.parameters(), lr=LEARNING_RATE, eps=1e-5)
        
        # BC Loss for Movement Head
        self.bc_loss_fn = nn.CrossEntropyLoss()
        self.bc_coef = BC_COEFFICIENT

    def select_actions(self, states):
        with torch.no_grad():
            states_np = np.array(states, dtype=np.float32)
            state_tensor = torch.tensor(states_np, dtype=torch.float32, device=self.device)
            # values is (Batch, 2)
            actions, log_probs, _, values = self.policy.get_action_and_value(state_tensor)
        return actions.cpu().numpy(), log_probs.cpu().numpy(), values.cpu().numpy()

    def update(self, buffer):
        total_policy_loss = 0
        total_bc_loss = 0

        for _ in range(PPO_EPOCHS):
            for state, action, old_log_prob, advantage, returns, expert_actions in buffer.get_batches():
                
                # --- 1. RE-CALCULATE LOGITS FOR BC ---
                hidden = self.policy.actor(state)
                move1_logits = self.policy.move_forward_back_head(hidden)
                move2_logits = self.policy.move_left_right_head(hidden)
                
                # --- 2. GET CURRENT PROBS & VALUES (Dual Head) ---
                _, new_log_prob, entropy, new_value = self.policy.get_action_and_value(state, action)
                # new_value, returns, advantage are all (Batch, 2)
                
                # --- 3. AIM HEAD (PPO Only) ---
                # We only use the 0th index (Aim) for Policy Gradient
                aim_log_ratio = new_log_prob[:, 0] - old_log_prob[:, 0]
                aim_ratio = torch.exp(aim_log_ratio)

                # Normalize AIM advantage only
                aim_adv = advantage[:, 0]
                aim_adv_norm = (aim_adv - aim_adv.mean()) / (aim_adv.std() + 1e-8)
                
                surr1 = aim_ratio * aim_adv_norm
                surr2 = torch.clamp(aim_ratio, 1.0 - CLIP_EPSILON, 1.0 + CLIP_EPSILON) * aim_adv_norm
                policy_loss = -torch.min(surr1, surr2).mean()

                # --- 4. MOVEMENT HEAD (BC Only) ---
                # We DO NOT apply PPO loss to movement here, because we want it to clone the expert perfectly.
                loss_move1 = self.bc_loss_fn(move1_logits, expert_actions[:, 0])
                loss_move2 = self.bc_loss_fn(move2_logits, expert_actions[:, 1])
                bc_loss = (loss_move1 + loss_move2) * self.bc_coef
                
                # --- 5. VALUE LOSS (Both Heads) ---
                # We train the critic to estimate BOTH Aim Rewards and Move Rewards
                # This ensures the Move Critic is pre-trained on "Survival Value" for the next curriculum step
                value_loss = 0.5 * ((new_value - returns) ** 2).mean()
                
                entropy_loss = -entropy * ENTROPY_COEF
                
                loss = policy_loss + value_loss * VALUE_COEF + entropy_loss + bc_loss

                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.policy.parameters(), MAX_GRAD_NORM)
                self.optimizer.step()
                
                total_bc_loss += bc_loss.item()
        
        return policy_loss.item(), value_loss.item(), entropy.item(), total_bc_loss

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

class GameEnv:
    def __init__(self, env_id=0, render=False):
        self.env_id = env_id
        self.render_mode = render
        if self.render_mode:
            pygame.init()
            self.screen = pygame.display.set_mode((SCREEN_WIDTH, SCREEN_HEIGHT))
            pygame.display.set_caption(f"Step 2: Aim PPO + Move BC - Env {env_id+1}")
            self.clock = pygame.time.Clock()
            self.font = pygame.font.SysFont("monospace", 14)
        
        self.base_state_dim = 16
        self.state_dim = self.base_state_dim * HISTORY_FRAMES
        self.frame_count = 0
        
        self.p1_history = deque(maxlen=HISTORY_FRAMES)
        self.p2_history = deque(maxlen=HISTORY_FRAMES)
        
        self.randomizer_p1 = MovementRandomizerBot() 
        self.randomizer_p2 = MovementRandomizerBot() 
        self.prev_aim_norm = 0.0 # Stores previous action normalized (-1 to 1) 
        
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

        self.p1 = Player(x1, y1, angle1, WHITE) 
        self.p2 = Player(x2, y2, angle2, RED)   

        self.p1.reset_stats()
        self.p2.reset_stats()
        self.frame_count = 0
        
        self.p1_history.clear()
        self.p2_history.clear()
        
        self.randomizer_p1 = MovementRandomizerBot()
        self.randomizer_p2 = MovementRandomizerBot()
        self.randomizer_p2.profile_timer += random.uniform(0.5, 1.5)
        self.prev_aim_norm = 0.0 # Reset to neutral (no spin) on new episode

        initial_obs_p1 = self._get_current_observation(self.p1, self.p2)
        initial_obs_p2 = self._get_current_observation(self.p2, self.p1)
        
        for _ in range(HISTORY_FRAMES):
            self.p1_history.append(initial_obs_p1)
            self.p2_history.append(initial_obs_p2)
            
        return self._get_observation_with_history(self.p1_history)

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
        
    def _calculate_rewards(self, p1, p2, current_aim_idx):
        r_aim, r_move = 0.0, 0.0
        rewards1_breakdown = {}

        # 1. Living Punishment (Survival) -> MOVE
        living_punishment = -0.01
        r_move += living_punishment
        rewards1_breakdown['1_living'] = living_punishment

        # 2. HP Change
        # Damage Dealt -> AIM
        if p2.prev_hp > p2.hp:
            damage_dealt = (p2.prev_hp - p2.hp) * 3.0
            r_aim += damage_dealt
            rewards1_breakdown['3_damage_dealt'] = damage_dealt
        
        # Damage Taken -> MOVE
        if p1.prev_hp > p1.hp:
            damage_taken = (p1.hp - p1.prev_hp) * 1.0 # Negative
            r_move += damage_taken
            rewards1_breakdown['3_damage_taken'] = damage_taken
            
        # Healing -> AIM (Reward for hitting)
        if p1.hp > p1.prev_hp:
             heal_val = (p1.hp - p1.prev_hp) * 1.0
             r_aim += heal_val

        # 3. Wall Punishment -> MOVE
        if p1.was_touching_wall:
            wall_punish = -0.5 * (1 + p1.time_touching_wall)
            r_move += wall_punish
            rewards1_breakdown['4_wall'] = wall_punish

        dist = math.hypot(p1.x - p2.x, p1.y - p2.y)
        angle_p1_to_p2 = math.atan2(p2.y - p1.y, p2.x - p1.x)
        p1_view_angle_to_p2 = normalize_angle(angle_p1_to_p2 - p1.angle)
        
        half_angle_p2 = math.asin(PLAYER_RADIUS / dist) if dist > PLAYER_RADIUS else math.pi / 2
        miss_by_p1 = max(0, abs(p1_view_angle_to_p2) - half_angle_p2)
        
        # 4. Tracking/Miss -> AIM
        if miss_by_p1 > 0:
            own_miss_punish_p1 = -3 * (1 - math.exp(-miss_by_p1))
            r_aim += own_miss_punish_p1
            rewards1_breakdown['8_own_miss'] = own_miss_punish_p1
        else:
            on_target_reward = 5
            r_aim += on_target_reward
            rewards1_breakdown['9_tracking'] = on_target_reward
            
        # --- 5. ENERGY TAX (New Implementation) ---
        # Normalize action index to range [-1.0, 1.0]
        # 0 = Max Left, 125 = Neutral, 249 = Max Right
        center = (AIM_ACTIONS - 1) / 2.0
        current_aim_norm = (current_aim_idx - center) / center
        
        # Calculate how much the "throttle" changed
        delta = abs(current_aim_norm - self.prev_aim_norm)
        
        # Max possible change is 2.0 (going from -1.0 to 1.0 instantly)
        max_delta = 2.0 
        ratio = delta / max_delta
        
        # SQUARE ROOT SCALING
        # Sqrt(0.01) = 0.1  -> Small jitter = 10% penalty
        # Sqrt(1.0)  = 1.0  -> Huge flick   = 100% penalty
        energy_penalty_raw = math.sqrt(ratio + 1e-6) 
        
        # Weighting: Adjust this to tune harshness
        ENERGY_TAX_WEIGHT = 0.5 
        
        energy_tax = -1.0 * energy_penalty_raw * ENERGY_TAX_WEIGHT
        
        r_aim += energy_tax
        rewards1_breakdown['4_energy_tax'] = energy_tax
        
        # Update previous for next frame
        self.prev_aim_norm = current_aim_norm

        return np.array([r_aim, r_move]), rewards1_breakdown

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
        
    def step(self, action1):
        p1, p2 = self.p1, self.p2
        
        aim1 = int(action1[0])
        self.randomizer_p1.update(PHYSICS_DT)
        move1_f, move1_b, move1_l, move1_r = self.randomizer_p1.get_movement_flags()
        
        # Expert Labels for BC
        if move1_f and not move1_b: expert_move_axis1 = 0 
        elif move1_b and not move1_f: expert_move_axis1 = 2 
        else: expert_move_axis1 = 1
            
        if move1_l and not move1_r: expert_move_axis2 = 0 
        elif move1_r and not move1_l: expert_move_axis2 = 2 
        else: expert_move_axis2 = 1

        self.randomizer_p2.update(PHYSICS_DT)
        move2_f, move2_b, move2_l, move2_r = self.randomizer_p2.get_movement_flags()
        
        angle_to_p1 = math.atan2(p1.y - p2.y, p1.x - p2.x)
        p2.angle = angle_to_p1 
        
        p1.prev_hp, p2.prev_hp = p1.hp, p2.hp
        
        if self.frame_count % AIM_DECISION_INTERVAL == 0:
            p1.update_aim_ai(aim1, PHYSICS_DT * AIM_DECISION_INTERVAL)
        
        p1.update_physics(PHYSICS_DT, move1_f, move1_b, move1_l, move1_r, p2)
        p2.update_physics(PHYSICS_DT, move2_f, move2_b, move2_l, move2_r, p1)

        hit1 = self._check_hitscan_no_damage(p1, p2)
        hit2 = self._check_hitscan_no_damage(p2, p1)
        
        p1.shot_counter += 1
        if p1.shot_counter >= PHYSICS_FPS / FIRE_RATE:
            p1.shots_fired += 1
            p1.shot_counter = 0
            if hit1:
                p2.take_damage(BULLET_DAMAGE)
                p1.heal(HEAL_ON_HIT)
                p1.shots_hit += 1
                
        p2.shot_counter += 1
        if p2.shot_counter >= PHYSICS_FPS / FIRE_RATE:
            p2.shots_fired += 1
            p2.shot_counter = 0
            if hit2:
                p1.take_damage(BULLET_DAMAGE)
                p2.heal(HEAL_ON_HIT)
                p2.shots_hit += 1
        
        self.game_timer -= PHYSICS_DT
        self.frame_count += 1
        
        if self.frame_count % HISTORY_INTERVAL == 0:
            self.p1_history.append(self._get_current_observation(p1, p2))
            self.p2_history.append(self._get_current_observation(p2, p1))

        # --- Pass aim1 (action index) to reward function ---
        r1, r1_break = self._calculate_rewards(p1, p2, aim1)
        # ---------------------------------------------------

        done = not p1.alive or not p2.alive or self.game_timer <= 0
        
        if done:
            if p1.alive and not p2.alive: 
                r1[0] += 50.0 # Aim Head Win
                r1[1] += 50.0 # Move Head Win
                r1_break['2_win'] = 50.0
            elif not p1.alive and p2.alive: 
                r1[0] -= 50.0 
                r1[1] -= 50.0 
                r1_break['2_loss'] = -50.0
            else:
                 r1[0] -= 25.0
                 r1[1] -= 25.0
            
        obs1 = self._get_observation_with_history(self.p1_history)
        
        info = {
            'rewards1': r1_break,
            'expert_move': (expert_move_axis1, expert_move_axis2)
        }

        return obs1, r1, done, info

    def render(self, info=None):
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
        
        keys_text = self.font.render(f"P1(Agent) Move: {self.randomizer_p1.current_keys} | P2 Move: {self.randomizer_p2.current_keys}", True, YELLOW)
        self.screen.blit(keys_text, (10, 10))

        acc1 = self.p1.shots_hit / self.p1.shots_fired if self.p1.shots_fired > 0 else 0
        acc1_str = f"Agent Acc: {acc1:.0%} ({self.p1.shots_hit}/{self.p1.shots_fired})"
        acc1_text = self.font.render(acc1_str, True, WHITE)
        self.screen.blit(acc1_text, (10, SCREEN_HEIGHT - 25))

        if info:
            self._render_reward_breakdown(info['rewards1'], "Agent Rewards", SCREEN_WIDTH - 200)

        pygame.display.flip()
        self.clock.tick(PHYSICS_FPS)
        return True
    
    def _render_reward_breakdown(self, rewards, title, x_pos):
        y_pos = 30
        title_text = self.font.render(title, True, WHITE)
        self.screen.blit(title_text, (x_pos, y_pos))
        y_pos += 20
        total_reward = 0
        
        for key, value in sorted(rewards.items()):
            if value != 0:
                text = self.font.render(f"{key}: {value:.4f}", True, GREEN if value > 0 else RED)
                self.screen.blit(text, (x_pos, y_pos))
                y_pos += 15
                total_reward += value
        
        total_text = self.font.render(f"Total: {total_reward:.4f}", True, WHITE)
        self.screen.blit(total_text, (x_pos, y_pos))

    def close(self):
        if self.render_mode:
            pygame.quit()

def main():
    writer = SummaryWriter(log_dir="runs/step2_curriculum")
    
    envs = [GameEnv(env_id=i, render=(i == 0)) for i in range(NUM_ENVS)]
    state_dim = envs[0].state_dim
    
    agent = PPOAgent(state_dim, DEVICE)

    try:
        # Load model with strict=False to allow for slight architecture mismatches if coming from Step 1 (single head)
        # However, since we are building this FOR future compatibility, we assume scratch or previous Step 1 was also dual-head aware.
        # If Step 1 was single head, this will fail or require careful loading. 
        # For curriculum, usually we just load the weights.
        agent.policy.load_state_dict(torch.load("aim_curriculum_model.pth", map_location=DEVICE), strict=False)
        print(">>> SUCCESS: Loaded 'aim_curriculum_model.pth'.")
    except Exception as e:
        print(f">>> WARNING: Could not load Step 1 model ({e}). Starting fresh.")
    
    buffer = RolloutBuffer(N_STEPS, state_dim, NUM_ENVS, DEVICE)
    episode_accuracies = []

    global_step = 0
    obs_buffers = [deque(maxlen=DELAY_FRAMES + 1) for _ in range(NUM_ENVS)]
    initial_obs_list = []
    for i, env in enumerate(envs):
        obs = env.reset()
        for _ in range(DELAY_FRAMES + 1):
            obs_buffers[i].append(obs)
        initial_obs_list.append(obs_buffers[i][0])

    obs_list = initial_obs_list
    dones = [False] * NUM_ENVS
    
    print("--- Starting Step 2: Aim PPO + Move BC (Dual Head) ---")
    
    update_idx = 0
    try:
        while True:
            update_idx += 1
            
            for step in range(N_STEPS):
                global_step += 1
                
                actions, log_probs, values = agent.select_actions(obs_list)
                
                next_obs_list = []
                rewards_list = []
                new_dones = []
                info_list = []
                step_expert_moves = [] 
                
                for i, env in enumerate(envs):
                    next_obs_raw, reward, done, info = env.step(actions[i])
                    step_expert_moves.append(info['expert_move'])
                    
                    obs_buffers[i].append(next_obs_raw)
                    next_obs_list.append(obs_buffers[i][0])
                    rewards_list.append(reward)
                    new_dones.append(done)
                    info_list.append(info)
                    
                    if done:
                        p1_acc = env.p1.shots_hit / env.p1.shots_fired if env.p1.shots_fired > 0 else 0
                        episode_accuracies.append(p1_acc)
                        obs_reset = env.reset()
                        obs_buffers[i].clear()
                        for _ in range(DELAY_FRAMES + 1):
                            obs_buffers[i].append(obs_reset)
                        next_obs_list[i] = obs_buffers[i][0]

                np_obs = np.array(obs_list)
                np_rewards = np.array(rewards_list) # (N, 2)
                np_new_dones = np.array(new_dones)
                np_expert_moves = np.array(step_expert_moves)
                
                buffer.add(np_obs, actions, log_probs, np_rewards, values, np_new_dones, np_expert_moves)
                
                obs_list = next_obs_list
                dones = new_dones
                
                if not envs[0].render(info_list[0]):
                    raise KeyboardInterrupt

            with torch.no_grad():
                obs_array = np.array(obs_list)
                _, _, _, next_values = agent.policy.get_action_and_value(torch.tensor(obs_array, dtype=torch.float32, device=DEVICE))
                next_values = next_values.cpu().numpy()
                
            buffer.compute_returns_and_advantages(torch.tensor(next_values, device=DEVICE), torch.tensor(dones, dtype=torch.float32, device=DEVICE))
            
            avg_reward = buffer.rewards.sum(dim=1).mean().item()
            policy_loss, value_loss, entropy, bc_loss = agent.update(buffer)
            buffer.reset()
            
            writer.add_scalar("Loss/Policy_Loss", policy_loss, update_idx)
            writer.add_scalar("Loss/Value_Loss", value_loss, update_idx)
            writer.add_scalar("Loss/BC_Loss", bc_loss, update_idx)
            writer.add_scalar("Metrics/Average_Reward", avg_reward, update_idx)
            
            if episode_accuracies:
                avg_accuracy = sum(episode_accuracies) / len(episode_accuracies)
                writer.add_scalar("Metrics/Average_Accuracy", avg_accuracy, update_idx)
                print(f"Update {update_idx} | Reward: {avg_reward:.2f} | Acc: {avg_accuracy:.1%} | BC Loss: {bc_loss:.3f}")
                episode_accuracies = []
            else:
                print(f"Update {update_idx} | Reward: {avg_reward:.2f} | BC Loss: {bc_loss:.3f}")
            
            torch.save(agent.policy.state_dict(), "aim_dodge_curriculum_model.pth")
            
    except KeyboardInterrupt:
        print("Training interrupted.")
    finally:
        for env in envs: env.close()
        writer.close()
        
if __name__ == "__main__":
    main()