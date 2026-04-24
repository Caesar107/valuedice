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

"""Implementations of imitation learning algorithms."""

from __future__ import absolute_import
from __future__ import division
from __future__ import print_function
import csv
import os
import random
import time
from absl import app
from absl import flags
from absl import logging
import numpy as np
import gym
import tensorflow.compat.v2 as tf
from tf_agents.replay_buffers import tf_uniform_replay_buffer
from tf_agents.specs import tensor_spec
from tqdm import tqdm
from value_dice import data_utils
from value_dice import gail
from value_dice import twin_sac
from value_dice import value_dice
from value_dice import wrappers
import pybullet_envs

FLAGS = flags.FLAGS

flags.DEFINE_string('env_name', 'HalfCheetah-v2',
                    'Environment for training/evaluation.')
flags.DEFINE_integer('seed', 42, 'Fixed random seed for training.')
flags.DEFINE_integer('sample_batch_size', 256, 'Batch size.')
flags.DEFINE_integer('actor_update_freq', 1, 'Update actor every N steps.')
flags.DEFINE_float('discount', 0.99, 'Discount used for returns.')
flags.DEFINE_float('replay_regularization', 0.0, 'Amount of replay mixing.')
flags.DEFINE_float('nu_lr', 1e-3, 'nu network learning rate.')
flags.DEFINE_float('actor_lr', 1e-5, 'Actor learning rate.')
flags.DEFINE_float('critic_lr', 1e-3, 'Critic learning rate.')
flags.DEFINE_float('sac_alpha', 0.1, 'SAC temperature.')
flags.DEFINE_float('tau', 0.005,
                   'Soft update coefficient for the target network.')
flags.DEFINE_integer('hidden_size', 256, 'Hidden size.')
flags.DEFINE_integer('updates_per_step', 1, 'Updates per time step.')
flags.DEFINE_integer('max_timesteps', int(5e5) + 1, 'Max timesteps to train.')
flags.DEFINE_integer('num_trajectories', 1, 'Number of trajectories to use.')
flags.DEFINE_integer('num_random_actions', int(1e3),
                     'Fill replay buffer with N random actions.')
flags.DEFINE_integer('start_training_timesteps', int(1e3),
                     'Start training when replay buffer contains N timesteps.')
flags.DEFINE_string('expert_dir', None, 'Directory to load expert demos.')
flags.DEFINE_string('save_dir', None, 'Directory to save results to.')
flags.DEFINE_string('dataset_type', None, 'Dataset type for D4RL format: medexp, medium, or medrep.')
flags.DEFINE_boolean('learn_alpha', True,
                     'Whether to learn temperature for SAC.')
flags.DEFINE_boolean('normalize_states', True,
                     'Normalize states using expert stats.')
flags.DEFINE_integer('log_interval', int(1e3), 'Log every N timesteps.')
flags.DEFINE_integer('eval_interval', 500, 'Evaluate every N timesteps.')
flags.DEFINE_enum('algo', 'value_dice', ['bc', 'dac', 'value_dice'],
                  'Algorithm to use to compute occupancy ration.')
flags.DEFINE_integer('absorbing_per_episode', 10,
                     'A number of absorbing states per episode to add.')
flags.DEFINE_integer('max_expert_steps', None,
                     'If set, truncate expert data to this many transitions.')


def _update_pbar_msg(pbar, total_timesteps):
  """Update the progress bar with the current training phase."""
  if total_timesteps < FLAGS.start_training_timesteps:
    msg = 'not training'
  else:
    msg = 'training'
  if total_timesteps < FLAGS.num_random_actions:
    msg += ' rand acts'
  else:
    msg += ' policy acts'
  if pbar.desc != msg:
    pbar.set_description(msg)


def add_samples_to_replay_buffer(replay_buffer, obs, action, next_obs):
  """Add a transition to a replay buffer.

  Args:
    replay_buffer: a replay buffer to add samples to.
    obs: observation.
    action: action.
    next_obs: next observation.
  """
  replay_buffer.add_batch((np.array([obs.astype(np.float32)]),
                           np.array([action.astype(np.float32)]),
                           np.array([next_obs.astype(np.float32)]),
                           np.array([[0]]).astype(np.float32),
                           np.array([[1.0]]).astype(np.float32)))


def evaluate(actor, env, num_episodes=10):
  """Evaluates the policy.

  Args:
    actor: A policy to evaluate.
    env: Environment to evaluate the policy on.
    num_episodes: A number of episodes to average the policy on.

  Returns:
    Averaged reward and a total number of steps.
  """
  total_timesteps = 0
  total_returns = 0

  for _ in range(num_episodes):
    state = env.reset()
    done = False
    while not done:
      action, _, _ = actor(np.array([state]))
      action = action[0].numpy()

      next_state, reward, done, _ = env.step(action)

      total_returns += reward
      total_timesteps += 1
      state = next_state

  return total_returns / num_episodes, total_timesteps / num_episodes


def main(_):
  tf.enable_v2_behavior()

  tf.random.set_seed(FLAGS.seed)
  np.random.seed(FLAGS.seed)
  random.seed(FLAGS.seed)

  # Map environment names to data directory names
  # Support both D4RL format (HalfCheetah-v2) and short names (cheetah, hopper, walker)
  def get_data_env_name(env_name):
    env_name_lower = env_name.lower()
    # D4RL format mappings
    if 'halfcheetah' in env_name_lower or 'cheetah' in env_name_lower:
      return 'halfcheetah'
    elif 'walker' in env_name_lower:
      return 'walker2d'
    elif 'hopper' in env_name_lower:
      return 'hopper'
    else:
      return env_name_lower
  
  # Map short names to D4RL gym environment names
  # Note: valuedice uses its own data loading, so we only need to create the base gym environment
  # (e.g., Hopper-v2), not the d4rl dataset-specific environments
  def get_gym_env_name(env_name, dataset_type=None):
    env_name_lower = env_name.lower()
    
    # If already in gym format (contains -v2 or -v3), use as is
    if '-v' in env_name_lower:
      return env_name
    
    # Map short names to standard gym format (matching clare project usage)
    if 'halfcheetah' in env_name_lower or 'cheetah' in env_name_lower:
      return 'HalfCheetah-v2'
    elif 'walker' in env_name_lower:
      return 'Walker2d-v2'
    elif 'hopper' in env_name_lower:
      return 'Hopper-v2'
    else:
      return env_name
  
  # Determine data path
  data_env_name = get_data_env_name(FLAGS.env_name)
  
  # Normalize paths to handle relative paths correctly
  # Get the directory where train_eval.py is located (value_dice directory)
  script_dir = os.path.dirname(os.path.abspath(__file__))
  # Get the project root (valuedice directory)
  project_root = os.path.dirname(script_dir)
  
  if FLAGS.expert_dir:
    # If absolute path, use as is
    if os.path.isabs(FLAGS.expert_dir):
      expert_dir = FLAGS.expert_dir
    else:
      # Resolve relative path from project root
      expert_dir_candidate = os.path.join(project_root, FLAGS.expert_dir)
      expert_dir_candidate = os.path.normpath(expert_dir_candidate)
      
      # If the resolved path doesn't exist, try resolving from current working directory
      if not os.path.exists(expert_dir_candidate):
        # Try resolving from current working directory (for backward compatibility)
        expert_dir_cwd = os.path.abspath(FLAGS.expert_dir)
        if os.path.exists(expert_dir_cwd):
          expert_dir = expert_dir_cwd
          print(f"Warning: Using expert_dir resolved from current directory: {expert_dir}")
        else:
          # Try ./expert_data as fallback
          fallback_dir = os.path.join(project_root, 'expert_data')
          if os.path.exists(fallback_dir):
            expert_dir = fallback_dir
            print(f"Warning: {expert_dir_candidate} not found, using fallback: {expert_dir}")
          else:
            expert_dir = expert_dir_candidate
      else:
        expert_dir = expert_dir_candidate
  else:
    raise ValueError("expert_dir must be specified")
  
  print(f"Resolved expert_dir: {expert_dir}")
  
  if FLAGS.dataset_type:
    # D4RL format: expert_data/{env_name}/{dataset_type}/
    dataset_path = os.path.join(expert_dir, data_env_name, FLAGS.dataset_type)
    # Check if dataset_type subdirectory exists
    if os.path.exists(dataset_path) and os.path.exists(os.path.join(dataset_path, 'states.npy')):
      filename = dataset_path
      print(f"Using dataset path: {filename}")
    else:
      # Fallback: use direct environment directory if dataset_type subdirectory doesn't exist
      potential_d4rl_path = os.path.join(expert_dir, data_env_name)
      if os.path.exists(potential_d4rl_path) and os.path.exists(os.path.join(potential_d4rl_path, 'states.npy')):
        print(f"Warning: dataset_type '{FLAGS.dataset_type}' subdirectory not found at {dataset_path}")
        print(f"Using direct directory instead: {potential_d4rl_path}")
        filename = potential_d4rl_path
      else:
        # Try to provide helpful error message
        print(f"Error: Could not find data at:")
        print(f"  - Dataset path: {dataset_path}")
        print(f"  - Direct path: {potential_d4rl_path}")
        raise ValueError(f"Could not find data. Checked:\n  - {dataset_path}\n  - {potential_d4rl_path}")
  else:
    # Try D4RL format first (direct directory with states.npy)
    potential_d4rl_path = os.path.join(expert_dir, data_env_name)
    if os.path.exists(potential_d4rl_path) and os.path.exists(os.path.join(potential_d4rl_path, 'states.npy')):
      filename = potential_d4rl_path
      print(f"Using D4RL format path: {filename}")
    else:
      # Original format: expert_dir/{env_name}.npz
      filename = os.path.join(expert_dir, FLAGS.env_name + '.npz')
      print(f"Using pillbox format path: {filename}")
  
  (expert_states, expert_actions, expert_next_states,
   expert_dones) = data_utils.load_expert_data(filename, FLAGS.num_trajectories)

  (expert_states, expert_actions, expert_next_states,
   expert_dones) = data_utils.subsample_trajectories(expert_states,
                                                     expert_actions,
                                                     expert_next_states,
                                                     expert_dones,
                                                     FLAGS.num_trajectories)
  print('# of demonstrations: {}'.format(expert_states.shape[0]))

  if FLAGS.max_expert_steps and expert_states.shape[0] > FLAGS.max_expert_steps:
    expert_states = expert_states[:FLAGS.max_expert_steps]
    expert_actions = expert_actions[:FLAGS.max_expert_steps]
    expert_next_states = expert_next_states[:FLAGS.max_expert_steps]
    expert_dones = expert_dones[:FLAGS.max_expert_steps]
    print('Truncated to {} expert steps'.format(FLAGS.max_expert_steps))

  if FLAGS.normalize_states:
    shift = -np.mean(expert_states, 0)
    scale = 1.0 / (np.std(expert_states, 0) + 1e-3)
    expert_states = (expert_states + shift) * scale
    expert_next_states = (expert_next_states + shift) * scale
  else:
    shift = None
    scale = None

  # Import d4rl to register D4RL environments (if available)
  # Note: valuedice uses its own data loading, so d4rl is only needed for environment registration
  try:
    import d4rl
  except ImportError:
    print("Warning: d4rl not installed. Some environments may not be available.")
  
  # Get gym environment name (convert short names to standard gym format)
  # We use base environments (Hopper-v2, Walker2d-v2, HalfCheetah-v2) since we load data separately
  gym_env_name = get_gym_env_name(FLAGS.env_name, FLAGS.dataset_type)
  print(f"Using gym environment: {gym_env_name} (from input: {FLAGS.env_name}, dataset_type: {FLAGS.dataset_type})")
  
  env = wrappers.create_il_env(gym_env_name, FLAGS.seed, shift, scale)

  eval_env = wrappers.create_il_env(gym_env_name, FLAGS.seed + 1, shift,
                                    scale)

  unwrap_env = env

  while hasattr(unwrap_env, 'env'):
    if isinstance(unwrap_env, wrappers.NormalizeBoxActionWrapper):
      expert_actions = unwrap_env.reverse_action(expert_actions)
      break
    unwrap_env = unwrap_env.env

  (expert_states, expert_actions, expert_next_states,
   expert_dones) = data_utils.add_absorbing_states(expert_states,
                                                   expert_actions,
                                                   expert_next_states,
                                                   expert_dones, env)

  if isinstance(env.action_space, gym.spaces.Box):
    spec = (
        tensor_spec.TensorSpec([env.observation_space.shape[0]], tf.float32,
                              'observation'),
        tensor_spec.TensorSpec([env.action_space.shape[0]], tf.float32, 'action'),
        tensor_spec.TensorSpec([env.observation_space.shape[0]], tf.float32,
                              'next_observation'),
        tensor_spec.TensorSpec([1], tf.float32, 'reward'),
        tensor_spec.TensorSpec([1], tf.float32, 'mask'),
    )
  else:
    spec = (
        tensor_spec.TensorSpec([env.observation_space.shape[0]], tf.float32,
                              'observation'),
        tensor_spec.TensorSpec([1], tf.float32, 'action'),
        tensor_spec.TensorSpec([env.observation_space.shape[0]], tf.float32,
                              'next_observation'),
        tensor_spec.TensorSpec([1], tf.float32, 'reward'),
        tensor_spec.TensorSpec([1], tf.float32, 'mask'),
    )

  # We need to store at most twice more transition due to
  # an extra absorbing to itself transition.
  replay_buffer = tf_uniform_replay_buffer.TFUniformReplayBuffer(
      spec, batch_size=1, max_length=FLAGS.max_timesteps * 2)

  for i in range(expert_states.shape[0]):
    # Overwrite rewards for safety. We still have to add them to the replay
    # buffer to maintain the same interface. Also always use a zero mask
    # since we need to always bootstrap for imitation learning.
    add_samples_to_replay_buffer(replay_buffer, expert_states[i],
                                 expert_actions[i], expert_next_states[i])

  replay_buffer_iter = iter(
      replay_buffer.as_dataset(sample_batch_size=FLAGS.sample_batch_size))

  policy_replay_buffer = tf_uniform_replay_buffer.TFUniformReplayBuffer(
      spec, batch_size=1, max_length=FLAGS.max_timesteps * 2)

  policy_replay_buffer_iter = iter(
      policy_replay_buffer.as_dataset(
          sample_batch_size=FLAGS.sample_batch_size))

  expert_states = tf.Variable(expert_states, dtype=tf.float32)
  expert_actions = tf.Variable(expert_actions, dtype=tf.float32)
  expert_next_states = tf.Variable(expert_next_states, dtype=tf.float32)
  expert_dones = tf.Variable(expert_dones, dtype=tf.float32)

  expert_dataset = tf.data.Dataset.from_tensor_slices(
      (expert_states, expert_actions, expert_next_states))
  expert_dataset = expert_dataset.repeat().shuffle(
      expert_states.shape[0]).batch(
          FLAGS.sample_batch_size, drop_remainder=True)

  expert_dataset_iter = iter(expert_dataset)

  hparam_str_dict = dict(
      seed=FLAGS.seed, algo=FLAGS.algo, env_name=FLAGS.env_name)
  if FLAGS.dataset_type:
    hparam_str_dict['dataset_type'] = FLAGS.dataset_type
  hparam_str = ','.join(['%s=%s' % (k, str(hparam_str_dict[k])) for k in
                         sorted(hparam_str_dict.keys())])
  
  # Create a safe directory name by replacing special characters
  # Windows doesn't allow = and some other characters in directory names
  safe_hparam_str = hparam_str.replace('=', '_').replace(',', '_')
  
  # Ensure save_dir exists
  if not os.path.exists(FLAGS.save_dir):
    os.makedirs(FLAGS.save_dir)
  
  # Create TensorBoard log directory if it doesn't exist
  tb_log_dir = os.path.join(FLAGS.save_dir, 'tb', safe_hparam_str)
  if not os.path.exists(tb_log_dir):
    os.makedirs(tb_log_dir)

  summary_writer = tf.summary.create_file_writer(tb_log_dir)

  csv_dir = os.path.join(FLAGS.save_dir, 'results', data_env_name,
                         FLAGS.dataset_type or 'default')
  os.makedirs(csv_dir, exist_ok=True)
  csv_filename = os.path.join(csv_dir, 'seed_{}.csv'.format(FLAGS.seed))
  csv_file = open(csv_filename, 'w', newline='')
  csv_writer = csv.writer(csv_file)
  csv_writer.writerow(['timestep', 'avg_return', 'avg_episode_length'])

  if 'dac' in FLAGS.algo:
    imitator = gail.RatioGANGP(env.observation_space.shape[0],
                               env.action_space.shape[0], FLAGS.log_interval)
  elif 'value_dice' in FLAGS.algo:
    if isinstance(env.action_space, gym.spaces.Box):
      imitator = value_dice.ValueDICE(
          env.observation_space.shape[0],
          env.action_space.shape[0],
          nu_lr=FLAGS.nu_lr,
          actor_lr=FLAGS.actor_lr,
          alpha_init=FLAGS.sac_alpha,
          hidden_size=256,
          log_interval=FLAGS.log_interval)
    else:
      imitator = value_dice.ValueDICE(
          env.observation_space.shape[0],
          env.action_space.n,
          nu_lr=FLAGS.nu_lr,
          actor_lr=FLAGS.actor_lr,
          alpha_init=FLAGS.sac_alpha,
          hidden_size=64,
          log_interval=FLAGS.log_interval,
          discrete=True)

  def get_imitation_learning_rewards(states, actions, _):
    return imitator.get_log_occupancy_ratio(states, actions)

  if 'value_dice' in FLAGS.algo:
    sac = imitator
  else:
    sac = twin_sac.SAC(
        env.observation_space.shape[0],
        env.action_space.shape[0],
        FLAGS.log_interval,
        actor_lr=FLAGS.actor_lr,
        critic_lr=FLAGS.critic_lr,
        learn_alpha=FLAGS.learn_alpha,
        alpha_init=FLAGS.sac_alpha,
        rewards_fn=get_imitation_learning_rewards)

  episode_return = 0
  episode_timesteps = 0
  done = True

  total_timesteps = 0
  previous_time = time.time()

  with tqdm(total=FLAGS.max_timesteps, desc='') as pbar:
    while total_timesteps < FLAGS.max_timesteps:
      _update_pbar_msg(pbar, total_timesteps)

      if total_timesteps % FLAGS.eval_interval == 0:
        logging.info('Performing policy eval.')
        average_returns, evaluation_timesteps = evaluate(sac.actor, eval_env)

        csv_writer.writerow([total_timesteps, average_returns, evaluation_timesteps])
        csv_file.flush()

        with summary_writer.as_default():
          tf.summary.scalar(
              'eval gym/average returns', average_returns, step=total_timesteps)
          tf.summary.scalar(
              'eval gym/average episode length',
              evaluation_timesteps,
              step=total_timesteps)
        logging.info('Eval: ave returns=%f, ave episode length=%f',
                     average_returns, evaluation_timesteps)

      if done:
        if episode_timesteps > 0:
          current_time = time.time()
          time_diff = current_time - previous_time
          # Avoid division by zero: use a minimum time difference
          if time_diff < 0.001:
            time_diff = 0.001  # Use 1ms as minimum to avoid division by zero
          
          with summary_writer.as_default():
            tf.summary.scalar(
                'train gym/returns', episode_return, step=total_timesteps)
            tf.summary.scalar(
                'train gym/FPS',
                episode_timesteps / time_diff,
                step=total_timesteps)

        obs = env.reset()
        episode_return = 0
        episode_timesteps = 0
        previous_time = time.time()

      # if total_timesteps < FLAGS.num_random_actions:
      #   action = env.action_space.sample()
      # else:
      #   if 'dac' in FLAGS.algo:
      #     _, sampled_action, _ = sac.actor(np.array([obs]))
      #     action = sampled_action[0].numpy()
      #   else:
      #     mean_action, _, _ = sac.actor(np.array([obs]))
      #     action = mean_action[0].numpy()
      #     action = (action + np.random.normal(
      #         0, 0.1, size=action.shape)).clip(-1, 1)

      # next_obs, reward, done, _ = env.step(action)

      # # done caused by episode truncation.
      # truncated_done = done and episode_timesteps + 1 == env._max_episode_steps  # pylint: disable=protected-access

      # if done and not truncated_done:
      #   next_obs = env.get_absorbing_state()

      # # Overwrite rewards for safety. We still have to add them to the replay
      # # buffer to maintain the same interface. Also always use a zero mask
      # # since we need to always bootstrap for imitation learning.
      # add_samples_to_replay_buffer(replay_buffer, obs, action, next_obs)

      # add_samples_to_replay_buffer(policy_replay_buffer, obs, action, next_obs)
      # if done and not truncated_done:
      #   # Add several absobrsing states to absorbing states transitions.
      #   for abs_i in range(FLAGS.absorbing_per_episode):
      #     if abs_i + episode_timesteps < env._max_episode_steps:  # pylint: disable=protected-access
      #       obs = env.get_absorbing_state()
      #       action = env.action_space.sample()
      #       next_obs = env.get_absorbing_state()

      #       add_samples_to_replay_buffer(replay_buffer, obs, action, next_obs)
      #       add_samples_to_replay_buffer(policy_replay_buffer, obs, action,
      #                                    next_obs)

      # episode_return += reward
      episode_timesteps += 1
      total_timesteps += 1
      pbar.update(1)

      # obs = next_obs

      if total_timesteps >= FLAGS.start_training_timesteps:
        with summary_writer.as_default():
          for _ in range(FLAGS.updates_per_step):
            if 'dac' in FLAGS.algo:
              imitator.update(expert_dataset_iter, policy_replay_buffer_iter)
            elif 'value_dice' in FLAGS.algo:
              imitator.update(
                  expert_dataset_iter,
                  policy_replay_buffer_iter,
                  FLAGS.discount,
                  replay_regularization=FLAGS.replay_regularization)

            if 'bc' in FLAGS.algo:
              sac.train_bc(expert_dataset_iter)
            elif 'dac' in FLAGS.algo:
              sac.train(
                  replay_buffer_iter,
                  discount=FLAGS.discount,
                  tau=FLAGS.tau,
                  target_entropy=-env.action_space.shape[0],
                  actor_update_freq=FLAGS.actor_update_freq)

  csv_file.close()
  logging.info('Results saved to %s', csv_filename)


if __name__ == '__main__':
  app.run(main)
