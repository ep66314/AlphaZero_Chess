"""Training entrypoint for a few chess-bot baselines (SL + self-play variants)."""
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import chess
import random
import os
from tqdm import tqdm
import matplotlib.pyplot as plt

from chess_net import ChessNet, board_to_tensor, move_to_index
from mcts import mcts_search, select_move_network_only
from data_utils import load_training_data, generate_random_opening_position


class ChessTrainer:
    """Unified trainer for all three approaches"""

    def __init__(self, device='cuda', num_blocks=4, num_channels=128):
        self.device = device
        self.num_blocks = num_blocks
        self.num_channels = num_channels

        # Create checkpoint directory
        os.makedirs('checkpoints', exist_ok=True)
        os.makedirs('logs', exist_ok=True)

    def create_model(self):
        """Create a new model"""
        model = ChessNet(num_blocks=self.num_blocks, num_channels=self.num_channels)
        return model.to(self.device)

    def train_supervised(self, num_epochs=10, batch_size=256, lr=0.001, save_path='checkpoints/model_sl.pth'):
        """
        Method 1: Supervised Learning from game database
        Baseline approach - learns from expert games
        """
        print("\n" + "="*60)
        print("TRAINING METHOD 1: SUPERVISED LEARNING")
        print("="*60)

        model = self.create_model()
        optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)

        # Load training data
        print("Loading training data...")
        training_data = load_training_data(num_games=500, use_sample=True)
        print(f"Loaded {len(training_data)} training examples")

        # Training loop
        history = {'policy_loss': [], 'value_loss': [], 'total_loss': []}

        for epoch in range(num_epochs):
            model.train()
            random.shuffle(training_data)

            epoch_policy_loss = 0
            epoch_value_loss = 0
            num_batches = 0

            # Batch training
            for i in tqdm(range(0, len(training_data), batch_size), desc=f"Epoch {epoch+1}/{num_epochs}"):
                batch = training_data[i:i+batch_size]

                # Prepare batch
                states = torch.tensor(np.array([d['state'] for d in batch]), dtype=torch.float32).to(self.device)
                policy_targets = torch.tensor(np.array([d['policy'] for d in batch]), dtype=torch.float32).to(self.device)
                value_targets = torch.tensor(np.array([[d['value']] for d in batch]), dtype=torch.float32).to(self.device)

                # Forward pass
                policy_logits, value_pred = model(states)

                # Compute losses
                policy_loss = nn.functional.cross_entropy(policy_logits, policy_targets)
                value_loss = nn.functional.mse_loss(value_pred, value_targets)
                total_loss = policy_loss + value_loss

                # Backward pass
                optimizer.zero_grad()
                total_loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()

                epoch_policy_loss += policy_loss.item()
                epoch_value_loss += value_loss.item()
                num_batches += 1

            # Record epoch stats
            avg_policy_loss = epoch_policy_loss / num_batches
            avg_value_loss = epoch_value_loss / num_batches
            avg_total_loss = avg_policy_loss + avg_value_loss

            history['policy_loss'].append(avg_policy_loss)
            history['value_loss'].append(avg_value_loss)
            history['total_loss'].append(avg_total_loss)

            print(f"Epoch {epoch+1}: Policy Loss = {avg_policy_loss:.4f}, Value Loss = {avg_value_loss:.4f}")

        # Save model
        torch.save(model.state_dict(), save_path)
        print(f"Model saved to {save_path}")

        return model, history

    def train_selfplay_rl(self, num_iterations=20, games_per_iteration=25,
                          mcts_simulations=50, batch_size=256, lr=0.001,
                          save_path='checkpoints/model_sl_rl.pth'):
        """
        Method 2: Self-Play Reinforcement Learning (self-play)
        Starts from supervised baseline, then self-play improves
        """
        print("\n" + "="*60)
        print("TRAINING METHOD 2: SELF-PLAY RL (AlphaZero)")
        print("="*60)

        # Start from supervised baseline
        model = self.create_model()
        if os.path.exists('checkpoints/model_sl.pth'):
            print("Loading supervised learning baseline...")
            model.load_state_dict(torch.load('checkpoints/model_sl.pth', map_location=self.device))
        else:
            print("Warning: No supervised baseline found, starting from scratch")

        optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)

        history = {'policy_loss': [], 'value_loss': [], 'total_loss': []}
        replay_buffer = []
        max_buffer_size = 10000

        for iteration in range(num_iterations):
            print(f"\nIteration {iteration+1}/{num_iterations}")

            # Self-play games
            print(f"Generating {games_per_iteration} self-play games...")
            iteration_data = []

            for game_idx in tqdm(range(games_per_iteration), desc="Self-play"):
                game_data = self.play_selfplay_game(model, mcts_simulations)
                iteration_data.extend(game_data)

            # Add to replay buffer
            replay_buffer.extend(iteration_data)
            if len(replay_buffer) > max_buffer_size:
                replay_buffer = replay_buffer[-max_buffer_size:]

            print(f"Replay buffer size: {len(replay_buffer)}")

            # Training on replay buffer
            model.train()
            random.shuffle(replay_buffer)

            epoch_policy_loss = 0
            epoch_value_loss = 0
            num_batches = 0

            for i in tqdm(range(0, min(len(replay_buffer), 5000), batch_size), desc="Training"):
                batch = replay_buffer[i:i+batch_size]

                # Prepare batch
                states = torch.tensor(np.array([d['state'] for d in batch]), dtype=torch.float32).to(self.device)
                policy_targets = torch.tensor(np.array([d['policy'] for d in batch]), dtype=torch.float32).to(self.device)
                value_targets = torch.tensor(np.array([[d['value']] for d in batch]), dtype=torch.float32).to(self.device)

                # Forward pass
                policy_logits, value_pred = model(states)

                # Compute losses
                policy_loss = nn.functional.cross_entropy(policy_logits, policy_targets)
                value_loss = nn.functional.mse_loss(value_pred, value_targets)
                total_loss = policy_loss + value_loss

                # Backward pass
                optimizer.zero_grad()
                total_loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()

                epoch_policy_loss += policy_loss.item()
                epoch_value_loss += value_loss.item()
                num_batches += 1

            if num_batches > 0:
                avg_policy_loss = epoch_policy_loss / num_batches
                avg_value_loss = epoch_value_loss / num_batches
                avg_total_loss = avg_policy_loss + avg_value_loss

                history['policy_loss'].append(avg_policy_loss)
                history['value_loss'].append(avg_value_loss)
                history['total_loss'].append(avg_total_loss)

                print(f"Iter {iteration+1}: Policy Loss = {avg_policy_loss:.4f}, Value Loss = {avg_value_loss:.4f}")

        # Save model
        torch.save(model.state_dict(), save_path)
        print(f"Model saved to {save_path}")

        return model, history

    def train_curriculum_rl(self, num_iterations=20, games_per_iteration=25,
                           mcts_simulations=50, batch_size=256, lr=0.001,
                           save_path='checkpoints/model_curriculum.pth'):
        """
        Method 3: Curriculum Learning RL
        Progressively increases difficulty of starting positions
        """
        print("\n" + "="*60)
        print("TRAINING METHOD 3: CURRICULUM LEARNING RL")
        print("="*60)

        # Start from supervised baseline
        model = self.create_model()
        if os.path.exists('checkpoints/model_sl.pth'):
            print("Loading supervised learning baseline...")
            model.load_state_dict(torch.load('checkpoints/model_sl.pth', map_location=self.device))
        else:
            print("Warning: No supervised baseline found, starting from scratch")

        optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)

        history = {'policy_loss': [], 'value_loss': [], 'total_loss': []}
        replay_buffer = []
        max_buffer_size = 10000

        for iteration in range(num_iterations):
            print(f"\nIteration {iteration+1}/{num_iterations}")

            # Curriculum: increase difficulty over time
            # Start with positions after 0-5 moves, gradually increase
            max_opening_moves = min(5 + iteration, 20)
            print(f"Curriculum difficulty: max opening moves = {max_opening_moves}")

            # Self-play games with curriculum
            print(f"Generating {games_per_iteration} curriculum games...")
            iteration_data = []

            for game_idx in tqdm(range(games_per_iteration), desc="Curriculum play"):
                game_data = self.play_curriculum_game(model, mcts_simulations, max_opening_moves)
                iteration_data.extend(game_data)

            # Add to replay buffer
            replay_buffer.extend(iteration_data)
            if len(replay_buffer) > max_buffer_size:
                replay_buffer = replay_buffer[-max_buffer_size:]

            print(f"Replay buffer size: {len(replay_buffer)}")

            # Training on replay buffer
            model.train()
            random.shuffle(replay_buffer)

            epoch_policy_loss = 0
            epoch_value_loss = 0
            num_batches = 0

            for i in tqdm(range(0, min(len(replay_buffer), 5000), batch_size), desc="Training"):
                batch = replay_buffer[i:i+batch_size]

                # Prepare batch
                states = torch.tensor(np.array([d['state'] for d in batch]), dtype=torch.float32).to(self.device)
                policy_targets = torch.tensor(np.array([d['policy'] for d in batch]), dtype=torch.float32).to(self.device)
                value_targets = torch.tensor(np.array([[d['value']] for d in batch]), dtype=torch.float32).to(self.device)

                # Forward pass
                policy_logits, value_pred = model(states)

                # Compute losses
                policy_loss = nn.functional.cross_entropy(policy_logits, policy_targets)
                value_loss = nn.functional.mse_loss(value_pred, value_targets)
                total_loss = policy_loss + value_loss

                # Backward pass
                optimizer.zero_grad()
                total_loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()

                epoch_policy_loss += policy_loss.item()
                epoch_value_loss += value_loss.item()
                num_batches += 1

            if num_batches > 0:
                avg_policy_loss = epoch_policy_loss / num_batches
                avg_value_loss = epoch_value_loss / num_batches
                avg_total_loss = avg_policy_loss + avg_value_loss

                history['policy_loss'].append(avg_policy_loss)
                history['value_loss'].append(avg_value_loss)
                history['total_loss'].append(avg_total_loss)

                print(f"Iter {iteration+1}: Policy Loss = {avg_policy_loss:.4f}, Value Loss = {avg_value_loss:.4f}")

        # Save model
        torch.save(model.state_dict(), save_path)
        print(f"Model saved to {save_path}")

        return model, history

    def play_selfplay_game(self, model, mcts_simulations=50):
        """Play a self-play game and collect training data"""
        board = chess.Board()
        game_data = []
        move_count = 0
        max_moves = 100

        while not board.is_game_over() and move_count < max_moves:
            # Get state
            state = board_to_tensor(board)

            # MCTS to select move and get policy target
            temperature = 1.0 if move_count < 30 else 0.1  # Decrease exploration over time
            move, policy_target = mcts_search(board, model, mcts_simulations, temperature, self.device)

            # Store position
            game_data.append({
                'state': state,
                'policy': policy_target,
                'move_num': move_count
            })

            board.push(move)
            move_count += 1

        # Get game outcome
        result = board.result()
        if result == "1-0":
            winner = 1
        elif result == "0-1":
            winner = -1
        else:
            winner = 0

        # Add values to all positions
        for i, data in enumerate(game_data):
            # Flip value based on whose turn it was
            data['value'] = winner if i % 2 == 0 else -winner

        return game_data

    def play_curriculum_game(self, model, mcts_simulations=50, max_opening_moves=10):
        """Play a game from a random opening position (curriculum learning)"""
        # Start from random position
        board = generate_random_opening_position(max_opening_moves)

        game_data = []
        move_count = 0
        max_moves = 100

        while not board.is_game_over() and move_count < max_moves:
            # Get state
            state = board_to_tensor(board)

            # MCTS to select move and get policy target
            temperature = 1.0 if move_count < 30 else 0.1
            move, policy_target = mcts_search(board, model, mcts_simulations, temperature, self.device)

            # Store position
            game_data.append({
                'state': state,
                'policy': policy_target,
                'move_num': move_count
            })

            board.push(move)
            move_count += 1

        # Get game outcome
        result = board.result()
        if result == "1-0":
            winner = 1
        elif result == "0-1":
            winner = -1
        else:
            winner = 0

        # Add values to all positions (accounting for opening moves)
        for i, data in enumerate(game_data):
            # Total move number in game
            total_move_num = max_opening_moves + i
            data['value'] = winner if total_move_num % 2 == 0 else -winner

        return game_data


def plot_training_history(histories, labels, save_path='logs/training_curves.png'):
    """Plot training curves for comparison"""
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))

    metrics = ['policy_loss', 'value_loss', 'total_loss']
    titles = ['Policy Loss', 'Value Loss', 'Total Loss']

    for idx, (metric, title) in enumerate(zip(metrics, titles)):
        for history, label in zip(histories, labels):
            if metric in history and len(history[metric]) > 0:
                axes[idx].plot(history[metric], label=label, marker='o')

        axes[idx].set_xlabel('Epoch/Iteration')
        axes[idx].set_ylabel('Loss')
        axes[idx].set_title(title)
        axes[idx].legend()
        axes[idx].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"Training curves saved to {save_path}")
    plt.close()


def main():
    """Main training pipeline"""
    print("Chess Bot Training - Three Method Comparison")
    print("=" * 60)

    # Check device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    if device.type == 'cuda':
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")

    # Create trainer
    trainer = ChessTrainer(device=device, num_blocks=4, num_channels=128)

    histories = []
    labels = []

    # Method 1: Supervised Learning
    print("\n" + "="*60)
    print("Starting Method 1: Supervised Learning")
    print("="*60)
    model_sl, history_sl = trainer.train_supervised(
        num_epochs=10,
        batch_size=256,
        lr=0.001
    )
    histories.append(history_sl)
    labels.append('Supervised Learning')

    # Method 2: Self-Play RL
    print("\n" + "="*60)
    print("Starting Method 2: Self-Play RL")
    print("="*60)
    model_rl, history_rl = trainer.train_selfplay_rl(
        num_iterations=15,
        games_per_iteration=20,
        mcts_simulations=50,
        batch_size=256,
        lr=0.0005
    )
    histories.append(history_rl)
    labels.append('Self-Play RL')

    # Method 3: Curriculum RL
    print("\n" + "="*60)
    print("Starting Method 3: Curriculum Learning RL")
    print("="*60)
    model_curr, history_curr = trainer.train_curriculum_rl(
        num_iterations=15,
        games_per_iteration=20,
        mcts_simulations=50,
        batch_size=256,
        lr=0.0005
    )
    histories.append(history_curr)
    labels.append('Curriculum RL')

    # Plot training curves
    print("\nGenerating training curves...")
    plot_training_history(histories, labels)

    print("\n" + "="*60)
    print("TRAINING COMPLETE!")
    print("="*60)
    print("\nTrained models saved:")
    print("  - checkpoints/model_sl.pth (Supervised Learning)")
    print("  - checkpoints/model_sl_rl.pth (Self-Play RL)")
    print("  - checkpoints/model_curriculum.pth (Curriculum RL)")
    print("\nNext step: Run evaluation.py to compare models")


if __name__ == "__main__":
    main()
