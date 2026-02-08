"""Helpers for Stockfish-guided training experiments."""
import chess
import chess.engine
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import random
import os
from tqdm import tqdm
from pathlib import Path

from chess_net import ChessNet, board_to_tensor, move_to_index, get_legal_move_mask


class StockfishCritic:
    """Wrapper for Stockfish engine to provide position evaluations"""

    def __init__(self, depth=10, time_limit=0.1):
        """
        Initialize Stockfish critic

        Args:
            depth: Search depth (lower = faster but weaker)
            time_limit: Time limit per evaluation in seconds
        """
        self.depth = depth
        self.time_limit = time_limit
        self.engine = None
        self._init_engine()

    def _init_engine(self):
        """Initialize Stockfish engine"""
        # Try common Stockfish paths
        possible_paths = [
            '/usr/games/stockfish',
            '/usr/local/bin/stockfish',
            'stockfish',
            '/usr/bin/stockfish',
            'C:\\Program Files\\Stockfish\\stockfish.exe',
            'C:\\Program Files (x86)\\Stockfish\\stockfish.exe',
        ]

        for path in possible_paths:
            try:
                self.engine = chess.engine.SimpleEngine.popen_uci(path)
                print(f"✓ Stockfish found at: {path}")
                return
            except:
                continue

        # If not found, give installation instructions
        print("⚠ Stockfish not found!")
        print("\nTo install Stockfish:")
        print("  Ubuntu/Debian: sudo apt-get install stockfish")
        print("  macOS: brew install stockfish")
        print("  Windows: Download from https://stockfishchess.org/download/")
        print("\nOr specify custom path in stockfish_critic.py")
        raise RuntimeError("Stockfish engine not found")

    def evaluate_position(self, board):
        """
        Evaluate a chess position using Stockfish

        Returns:
            score: Position evaluation in pawns (positive = white advantage)
                   Normalized to roughly [-2, 2] for neural network training
        """
        if board.is_game_over():
            result = board.result()
            if result == "1-0":
                return 10.0  # White wins
            elif result == "0-1":
                return -10.0  # Black wins
            else:
                return 0.0  # Draw

        try:
            # Get Stockfish evaluation
            info = self.engine.analyse(
                board,
                chess.engine.Limit(depth=self.depth, time=self.time_limit)
            )

            score = info["score"].relative

            # Convert to pawn units and normalize
            if score.is_mate():
                # Mate score
                mate_in = score.mate()
                if mate_in > 0:
                    return 10.0  # Mate for side to move
                else:
                    return -10.0  # Mate against side to move
            else:
                # Centipawn score (100 = 1 pawn)
                cp_score = score.score() / 100.0
                # Clamp to reasonable range and normalize
                cp_score = max(-10, min(10, cp_score))
                return cp_score

        except Exception as e:
            print(f"Error evaluating position: {e}")
            return 0.0

    def get_best_move(self, board):
        """Get Stockfish's best move for a position"""
        if board.is_game_over():
            return None

        try:
            result = self.engine.play(
                board,
                chess.engine.Limit(depth=self.depth, time=self.time_limit)
            )
            return result.move
        except:
            return None

    def close(self):
        """Close the engine"""
        if self.engine:
            self.engine.quit()


class StockfishGuidedTrainer:
    """Train a chess model using Stockfish evaluations as the critic"""

    def __init__(self, device='cuda', num_blocks=4, num_channels=128,
                 stockfish_depth=10, stockfish_time=0.1):
        self.device = device
        self.num_blocks = num_blocks
        self.num_channels = num_channels

        # Initialize Stockfish
        print("Initializing Stockfish critic...")
        self.critic = StockfishCritic(depth=stockfish_depth, time_limit=stockfish_time)

        os.makedirs('checkpoints', exist_ok=True)
        os.makedirs('logs', exist_ok=True)

    def create_model(self):
        """Create a new model"""
        model = ChessNet(num_blocks=self.num_blocks, num_channels=self.num_channels)
        return model.to(self.device)

    def collect_stockfish_guided_data(self, model, num_games=50, max_moves=80):
        """
        Collect training data by playing games and using Stockfish evaluations

        For each position:
        - Model proposes moves
        - Stockfish evaluates resulting positions
        - Train to prefer moves leading to better Stockfish evaluations
        """
        print(f"Collecting Stockfish-guided data ({num_games} games)...")

        training_data = []

        for game_idx in tqdm(range(num_games), desc="Games"):
            board = chess.Board()
            game_positions = []

            move_count = 0
            while not board.is_game_over() and move_count < max_moves:
                # Current state
                state = board_to_tensor(board)

                # Get model's policy
                model.eval()
                with torch.no_grad():
                    tensor = torch.tensor(state, dtype=torch.float32).unsqueeze(0).to(self.device)
                    policy_logits, _ = model(tensor)
                    policy_probs = torch.softmax(policy_logits, dim=1).cpu().numpy()[0]

                # Get legal moves
                legal_moves = list(board.legal_moves)
                if not legal_moves:
                    break

                # Evaluate each legal move with Stockfish
                move_scores = []
                for move in legal_moves:
                    board.push(move)
                    score = self.critic.evaluate_position(board)
                    # Flip score if black to move (from black's perspective)
                    if not board.turn:  # After push, turn flipped
                        score = -score
                    move_scores.append(score)
                    board.pop()

                # Normalize scores to create target policy
                move_scores = np.array(move_scores)

                # Softmax with temperature to create policy target
                temperature = 0.5
                exp_scores = np.exp(move_scores / temperature)
                target_policy_dist = exp_scores / exp_scores.sum()

                # Create full policy target
                policy_target = np.zeros(4096, dtype=np.float32)
                for move, prob in zip(legal_moves, target_policy_dist):
                    idx = move_to_index(move)
                    if idx < 4096:
                        policy_target[idx] = prob

                # Get Stockfish's evaluation of current position as value target
                stockfish_value = self.critic.evaluate_position(board)
                # Normalize to [-1, 1]
                value_target = np.tanh(stockfish_value / 2.0)

                game_positions.append({
                    'state': state,
                    'policy': policy_target,
                    'value': value_target,
                    'best_score': max(move_scores)
                })

                # Select move based on Stockfish-guided policy (with some exploration)
                if random.random() < 0.2:  # 20% exploration
                    move = random.choice(legal_moves)
                else:
                    # Sample from Stockfish-guided distribution
                    move = legal_moves[np.random.choice(len(legal_moves), p=target_policy_dist)]

                board.push(move)
                move_count += 1

            training_data.extend(game_positions)

        print(f"Collected {len(training_data)} positions")
        return training_data

    def train_with_stockfish(self, num_iterations=20, games_per_iter=30,
                            batch_size=256, lr=0.001,
                            save_path='checkpoints/model_stockfish.pth'):
        """
        Train using Stockfish as critic

        This is like policy gradient/actor-critic, but with Stockfish as the critic
        """
        print("\n" + "="*60)
        print("TRAINING METHOD 4: STOCKFISH-GUIDED LEARNING")
        print("="*60)
        print("Using Stockfish as external critic to guide policy learning")

        # Start from supervised baseline if available
        model = self.create_model()
        if os.path.exists('checkpoints/model_sl.pth'):
            print("Loading supervised learning baseline as starting point...")
            model.load_state_dict(torch.load('checkpoints/model_sl.pth', map_location=self.device))
        else:
            print("Starting from random initialization")

        optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)

        history = {'policy_loss': [], 'value_loss': [], 'total_loss': []}
        replay_buffer = []
        max_buffer_size = 15000

        print(f"\nSettings:")
        print(f"  Iterations: {num_iterations}")
        print(f"  Games per iteration: {games_per_iter}")
        print(f"  Stockfish depth: {self.critic.depth}")
        print(f"  Stockfish time limit: {self.critic.time_limit}s")

        for iteration in range(num_iterations):
            print(f"\nIteration {iteration+1}/{num_iterations}")

            # Collect data using current policy + Stockfish evaluation
            iteration_data = self.collect_stockfish_guided_data(
                model,
                num_games=games_per_iter,
                max_moves=80
            )

            # Add to replay buffer
            replay_buffer.extend(iteration_data)
            if len(replay_buffer) > max_buffer_size:
                replay_buffer = replay_buffer[-max_buffer_size:]

            print(f"Replay buffer size: {len(replay_buffer)}")

            # Train on replay buffer
            model.train()
            random.shuffle(replay_buffer)

            epoch_policy_loss = 0
            epoch_value_loss = 0
            num_batches = 0

            for i in tqdm(range(0, min(len(replay_buffer), 7500), batch_size), desc="Training"):
                batch = replay_buffer[i:i+batch_size]

                states = torch.tensor(np.array([d['state'] for d in batch]), dtype=torch.float32).to(self.device)
                policy_targets = torch.tensor(np.array([d['policy'] for d in batch]), dtype=torch.float32).to(self.device)
                value_targets = torch.tensor(np.array([[d['value']] for d in batch]), dtype=torch.float32).to(self.device)

                # Forward pass
                policy_logits, value_pred = model(states)

                # Losses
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
        print(f"\nStockfish-guided model saved to {save_path}")

        # Close Stockfish
        self.critic.close()

        return model, history

    def __del__(self):
        """Cleanup"""
        if hasattr(self, 'critic') and self.critic:
            self.critic.close()


def main():
    """Test Stockfish-guided training"""
    print("="*60)
    print("STOCKFISH-GUIDED CHESS BOT TRAINING")
    print("="*60)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}\n")

    try:
        trainer = StockfishGuidedTrainer(
            device=device,
            num_blocks=4,
            num_channels=128,
            stockfish_depth=10,
            stockfish_time=0.1
        )

        model, history = trainer.train_with_stockfish(
            num_iterations=15,
            games_per_iter=20,
            batch_size=256,
            lr=0.001
        )

        print("\n✓ Stockfish-guided training complete!")

    except RuntimeError as e:
        print(f"\n✗ Error: {e}")
        print("\nPlease install Stockfish to use this training method.")


if __name__ == "__main__":
    main()
