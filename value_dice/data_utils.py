# coding=utf-8
# Copyright 2021 The Google Research Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Utils for data loading and preprocessing."""

import os
import random
import numpy as np
import gym


def load_expert_data(filename, max_trajs):
  """Loads expert trajectoris from a file.

  Args:
    filename: a filename or directory path to load the data.
    max_trajs: maximum number of trajectories to load.

  Returns:
    Numpy arrays that contain states, actions, next_states and dones
  """
  # Try to load D4RL format data first (from expert_data directory)
  if os.path.isdir(filename):
    # This is a directory path, try D4RL format
    if os.path.exists(os.path.join(filename, 'states.npy')):
      return load_d4rl_data(filename, max_trajs)
  
  # Original pillbox format loading
  envs = ['Pendulum-v0', 'LunarLander-v2', 'HalfCheetahBulletEnv-v0', 'Walker2DBulletEnv-v0',
          'HopperBulletEnv-v0', 'AntBulletEnv-v0']
  demos = None
  for env in envs:
    if env in filename:
      demos = np.load("../pillbox/experts/{0}/demos.npz".format(env), allow_pickle=True)
      break
  
  if demos is None:
    raise ValueError(f"Could not load data from {filename}. "
                     "For D4RL format, ensure directory contains states.npy, actions.npy, dones.npy. "
                     "For pillbox format, ensure file matches one of: {envs}")
  
  num_trajs = demos["num_trajs"]
  expert_states = []
  expert_actions = []
  expert_next_states = []
  expert_dones = []
  for traj in range(min(max_trajs, num_trajs)):
    expert_states.extend(demos[str(traj)].item()['states'][:-1])
    expert_next_states.extend(demos[str(traj)].item()['states'][1:])
    expert_actions.extend(demos[str(traj)].item()['actions'][:-1])
    l = len(demos[str(traj)].item()['states'])
    expert_dones.extend([False for _ in range(l - 2)] + [True])
  print('TOTAL DEMOS', len(expert_states))
  expert_states = np.array(expert_states)
  expert_actions = np.array(expert_actions)
  expert_next_states = np.array(expert_next_states)
  expert_dones = np.array(expert_dones)
  return expert_states, expert_actions, expert_next_states, expert_dones


def load_d4rl_data(data_dir, max_trajs=None):
  """Loads D4RL format expert data from directory.
  
  Expected directory structure:
    data_dir/
      states.npy
      actions.npy
      dones.npy
  
  Args:
    data_dir: directory containing states.npy, actions.npy, dones.npy
    max_trajs: maximum number of trajectories (not used for D4RL format, kept for compatibility)
  
  Returns:
    Numpy arrays that contain states, actions, next_states and dones
  """
  states_path = os.path.join(data_dir, 'states.npy')
  actions_path = os.path.join(data_dir, 'actions.npy')
  dones_path = os.path.join(data_dir, 'dones.npy')
  
  if not all(os.path.exists(p) for p in [states_path, actions_path, dones_path]):
    raise ValueError(f"D4RL format files not found in {data_dir}. Need states.npy, actions.npy, dones.npy")
  
  expert_states = np.load(states_path)
  expert_actions = np.load(actions_path)
  expert_dones = np.load(dones_path)
  
  # Handle 3D data (trajectories, timesteps, features) - flatten to 2D
  if expert_states.ndim == 3:
    # Reshape from (num_trajs, traj_len, state_dim) to (num_timesteps, state_dim)
    num_trajs, traj_len, state_dim = expert_states.shape
    expert_states = expert_states.reshape(-1, state_dim)
    expert_actions = expert_actions.reshape(-1, expert_actions.shape[-1])
    expert_dones = expert_dones.reshape(-1)
  
  # Ensure expert_dones is 1D boolean array
  expert_dones = expert_dones.flatten().astype(bool) if expert_dones.ndim > 1 else expert_dones.astype(bool)
  
  # Compute next_states from states
  expert_next_states = expert_states[1:].copy()
  # For the last state, next_state is the same (will be handled by dones)
  expert_next_states = np.vstack([expert_next_states, expert_states[-1:]])
  
  # Remove last state/action since next_state doesn't exist for terminal states
  expert_states = expert_states[:-1]
  expert_actions = expert_actions[:-1]
  expert_next_states = expert_next_states[:-1]
  expert_dones = expert_dones[:-1]
  
  print('TOTAL DEMOS (D4RL format):', len(expert_states))
  return expert_states, expert_actions, expert_next_states, expert_dones


def subsample_trajectories(expert_states, expert_actions, expert_next_states,
                           expert_dones, num_trajectories):
  """Extracts a random subset of trajectories.

  Args:
    expert_states: A numpy array with expert states.
    expert_actions: A numpy array with expert states.
    expert_next_states: A numpy array with expert states.
    expert_dones: A numpy array with expert states.
    num_trajectories: A number of trajectories to extract.

  Returns:
      Numpy arrays that contain states, actions, next_states and dones.
  """
  expert_states_traj = [[]]
  expert_actions_traj = [[]]
  expert_next_states_traj = [[]]
  expert_dones_traj = [[]]

  for i in range(expert_states.shape[0]):
    expert_states_traj[-1].append(expert_states[i])
    expert_actions_traj[-1].append(expert_actions[i])
    expert_next_states_traj[-1].append(expert_next_states[i])
    expert_dones_traj[-1].append(expert_dones[i])

    # Ensure expert_dones[i] is a scalar boolean value
    done_value = bool(expert_dones[i]) if isinstance(expert_dones[i], (np.ndarray, np.generic)) else bool(expert_dones[i])
    if done_value and i < expert_states.shape[0] - 1:
      expert_states_traj.append([])
      expert_actions_traj.append([])
      expert_next_states_traj.append([])
      expert_dones_traj.append([])

  shuffle_inds = list(range(len(expert_states_traj)))
  random.shuffle(shuffle_inds)
  shuffle_inds = shuffle_inds[:num_trajectories]
  expert_states_traj = [expert_states_traj[i] for i in shuffle_inds]
  expert_actions_traj = [expert_actions_traj[i] for i in shuffle_inds]
  expert_next_states_traj = [expert_next_states_traj[i] for i in shuffle_inds]
  expert_dones_traj = [expert_dones_traj[i] for i in shuffle_inds]

  def concat_trajectories(trajectories):
    return np.concatenate(trajectories, 0)

  expert_states = concat_trajectories(expert_states_traj)
  expert_actions = concat_trajectories(expert_actions_traj)
  expert_next_states = concat_trajectories(expert_next_states_traj)
  expert_dones = concat_trajectories(expert_dones_traj)

  return expert_states, expert_actions, expert_next_states, expert_dones


def add_absorbing_states(expert_states, expert_actions, expert_next_states,
                         expert_dones, env):
  """Adds absorbing states to trajectories.

  Args:
    expert_states: A numpy array with expert states.
    expert_actions: A numpy array with expert states.
    expert_next_states: A numpy array with expert states.
    expert_dones: A numpy array with expert states.
    env: A gym environment.

  Returns:
      Numpy arrays that contain states, actions, next_states and dones.
  """

  # First add 0 indicator to all non-absorbing states.
  # Ensure arrays are 2D (samples, features)
  if expert_states.ndim == 1:
    expert_states = expert_states.reshape(-1, 1)
  if expert_next_states.ndim == 1:
    expert_next_states = expert_next_states.reshape(-1, 1)
  
  # Pad along the last dimension (add absorbing state indicator)
  # For 2D array: pad_width should be ((before_axis0, after_axis0), (before_axis1, after_axis1))
  if expert_states.ndim == 2:
    pad_width = ((0, 0), (0, 1))
  else:
    pad_width = (0, 1)
  
  expert_states = np.pad(expert_states, pad_width, mode='constant')
  expert_next_states = np.pad(expert_next_states, pad_width, mode='constant')

  expert_states = [x for x in expert_states]
  expert_next_states = [x for x in expert_next_states]
  expert_actions = [x for x in expert_actions]
  expert_dones = [x for x in expert_dones]

  # Add absorbing states.
  i = 0
  current_len = 0
  while i < len(expert_states):
    current_len += 1
    if expert_dones[i] and current_len < env._max_episode_steps:  # pylint: disable=protected-access
      current_len = 0
      expert_states.insert(i + 1, env.get_absorbing_state())
      expert_next_states[i] = env.get_absorbing_state()
      expert_next_states.insert(i + 1, env.get_absorbing_state())
      if isinstance(env.action_space, gym.spaces.Box):
        expert_actions.insert(i + 1, np.zeros((env.action_space.shape[0],)))
      else:
        expert_actions.insert(i + 1, (0))
      expert_dones[i] = 0.0
      expert_dones.insert(i + 1, 1.0)
      i += 1
    i += 1

  expert_states = np.stack(expert_states)
  expert_next_states = np.stack(expert_next_states)
  expert_actions = np.stack(expert_actions)

  expert_dones = np.stack(expert_dones)

  return expert_states, expert_actions, expert_next_states, expert_dones
