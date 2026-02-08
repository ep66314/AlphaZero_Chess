"""Round-robin evaluation utilities (Elo + basic plots)."""
import torch
import chess
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm
import pandas as pd
import seaborn as sns

from chess_net import ChessNet, board_to_tensor, move_to_index
from mcts import mcts_search, select_move_network_only


class ChessEvaluator:
    """Evaluate and compare chess models"""

    def __init__(self, device='cuda'):
        self.device = device

    def play_game(self, model1, model2, use_mcts1=False, use_mcts2=False,
                  mcts_sims=100, max_moves=150, verbose=False):
        """
        Play a game between two models

        Returns:
            0 = draw, 1 = model1 wins, 2 = model2 wins
        """
        board = chess.Board()
        models = [model1, model2]
        use_mcts = [use_mcts1, use_mcts2]
        player_turn = 0
        move_count = 0

        while not board.is_game_over() and move_count < max_moves:
            model = models[player_turn]

            try:
                if use_mcts[player_turn]:
                    # Use MCTS
                    move, _ = mcts_search(board, model, num_simulations=mcts_sims,
                                        temperature=0, device=self.device)
                else:
                    # Use network policy only
                    move = select_move_network_only(board, model, device=self.device, temperature=0)

                board.push(move)
                move_count += 1
                player_turn = 1 - player_turn

            except Exception as e:
                if verbose:
                    print(f"Error during move: {e}")
                # If error, current player loses
                return 2 if player_turn == 0 else 1

        # Determine result
        if move_count >= max_moves:
            return 0  # Draw by move limit

        result = board.result()
        if result == "1-0":
            return 1
        elif result == "0-1":
            return 2
        else:
            return 0

    def run_tournament(self, models, model_names, use_mcts_flags,
                       num_games=50, mcts_sims=100):
        """
        Run round-robin tournament between all models

        Args:
            models: List of models
            model_names: List of model names
            use_mcts_flags: List of booleans indicating whether to use MCTS
            num_games: Number of games per matchup (half as white, half as black)
            mcts_sims: Number of MCTS simulations

        Returns:
            win_matrix: Matrix of win rates
            game_results: Detailed results
        """
        num_models = len(models)
        win_matrix = np.zeros((num_models, num_models))
        draw_matrix = np.zeros((num_models, num_models))

        # Results storage
        all_results = []

        print("\n" + "="*60)
        print("RUNNING TOURNAMENT")
        print("="*60)

        for i in range(num_models):
            for j in range(num_models):
                if i == j:
                    continue

                print(f"\n{model_names[i]} vs {model_names[j]}")
                wins = 0
                draws = 0

                for game_num in tqdm(range(num_games), desc=f"Match {i+1}-{j+1}"):
                    # Alternate colors
                    if game_num % 2 == 0:
                        # Model i plays white
                        result = self.play_game(
                            models[i], models[j],
                            use_mcts_flags[i], use_mcts_flags[j],
                            mcts_sims=mcts_sims
                        )
                        if result == 1:
                            wins += 1
                        elif result == 0:
                            draws += 0.5
                            draws_count = 1
                        else:
                            draws_count = 0
                    else:
                        # Model i plays black
                        result = self.play_game(
                            models[j], models[i],
                            use_mcts_flags[j], use_mcts_flags[i],
                            mcts_sims=mcts_sims
                        )
                        if result == 2:
                            wins += 1
                        elif result == 0:
                            draws += 0.5
                            draws_count = 1
                        else:
                            draws_count = 0

                    # Store result
                    all_results.append({
                        'model1': model_names[i],
                        'model2': model_names[j],
                        'game_num': game_num,
                        'result': result,
                        'winner': model_names[i] if (result == 1 and game_num % 2 == 0) or (result == 2 and game_num % 2 == 1) else (model_names[j] if result != 0 else 'Draw')
                    })

                win_rate = (wins + draws) / num_games
                draw_rate = (draws * 2) / num_games  # Convert back to actual draw count

                win_matrix[i, j] = win_rate
                draw_matrix[i, j] = draw_rate

                print(f"  Results: {wins:.1f} wins, {draw_rate*num_games/2:.1f} draws ({win_rate*100:.1f}% score)")

        return win_matrix, draw_matrix, all_results

    def calculate_elo(self, win_matrix, initial_elo=1500, k_factor=32, iterations=100):
        """
        Calculate ELO ratings from win matrix

        Args:
            win_matrix: Matrix of win rates (including draws as 0.5)
            initial_elo: Starting ELO for all players
            k_factor: ELO update rate
            iterations: Number of iterations to converge

        Returns:
            ELO ratings array
        """
        num_models = len(win_matrix)
        elo_ratings = np.full(num_models, initial_elo, dtype=float)

        for iteration in range(iterations):
            old_elo = elo_ratings.copy()

            for i in range(num_models):
                for j in range(num_models):
                    if i == j:
                        continue

                    # Expected score
                    expected = 1 / (1 + 10**((elo_ratings[j] - elo_ratings[i]) / 400))

                    # Actual score (from win matrix)
                    actual = win_matrix[i, j]

                    # Update rating
                    elo_ratings[i] += k_factor * (actual - expected)

            # Check convergence
            if np.max(np.abs(elo_ratings - old_elo)) < 0.01:
                break

        return elo_ratings

    def visualize_results(self, win_matrix, model_names, elo_ratings,
                         save_dir='logs'):
        """Create visualizations of tournament results"""
        import os
        os.makedirs(save_dir, exist_ok=True)

        # 1. Win rate heatmap
        plt.figure(figsize=(10, 8))
        sns.heatmap(win_matrix, annot=True, fmt='.2f', cmap='RdYlGn',
                   xticklabels=model_names, yticklabels=model_names,
                   vmin=0, vmax=1, cbar_kws={'label': 'Win Rate'})
        plt.title('Tournament Win Rate Matrix\n(Row vs Column)', fontsize=14, fontweight='bold')
        plt.xlabel('Opponent', fontsize=12)
        plt.ylabel('Player', fontsize=12)
        plt.tight_layout()
        plt.savefig(f'{save_dir}/win_matrix.png', dpi=300, bbox_inches='tight')
        print(f"Win matrix saved to {save_dir}/win_matrix.png")
        plt.close()

        # 2. ELO ratings bar chart
        plt.figure(figsize=(10, 6))
        colors = ['#3498db', '#e74c3c', '#2ecc71']
        bars = plt.bar(range(len(model_names)), elo_ratings, color=colors[:len(model_names)])
        plt.axhline(y=1500, color='gray', linestyle='--', alpha=0.5, label='Initial ELO')
        plt.xticks(range(len(model_names)), model_names, rotation=15, ha='right')
        plt.ylabel('ELO Rating', fontsize=12)
        plt.title('Final ELO Ratings Comparison', fontsize=14, fontweight='bold')
        plt.legend()
        plt.grid(axis='y', alpha=0.3)

        # Add value labels on bars
        for i, (bar, elo) in enumerate(zip(bars, elo_ratings)):
            height = bar.get_height()
            plt.text(bar.get_x() + bar.get_width()/2., height,
                    f'{int(elo)}',
                    ha='center', va='bottom', fontweight='bold')

        plt.tight_layout()
        plt.savefig(f'{save_dir}/elo_ratings.png', dpi=300, bbox_inches='tight')
        print(f"ELO ratings saved to {save_dir}/elo_ratings.png")
        plt.close()

        # 3. Performance summary
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

        # Average win rate
        avg_win_rates = []
        for i in range(len(model_names)):
            # Exclude self-play
            rates = [win_matrix[i, j] for j in range(len(model_names)) if i != j]
            avg_win_rates.append(np.mean(rates) * 100)

        ax1.bar(range(len(model_names)), avg_win_rates, color=colors[:len(model_names)])
        ax1.set_xticks(range(len(model_names)))
        ax1.set_xticklabels(model_names, rotation=15, ha='right')
        ax1.set_ylabel('Average Win Rate (%)', fontsize=12)
        ax1.set_title('Average Performance Against Others', fontsize=12, fontweight='bold')
        ax1.axhline(y=50, color='gray', linestyle='--', alpha=0.5)
        ax1.grid(axis='y', alpha=0.3)

        # ELO differences
        elo_diffs = elo_ratings - 1500
        colors_diff = ['green' if d > 0 else 'red' for d in elo_diffs]
        ax2.bar(range(len(model_names)), elo_diffs, color=colors_diff, alpha=0.7)
        ax2.set_xticks(range(len(model_names)))
        ax2.set_xticklabels(model_names, rotation=15, ha='right')
        ax2.set_ylabel('ELO Difference from Baseline (1500)', fontsize=12)
        ax2.set_title('ELO Improvement', fontsize=12, fontweight='bold')
        ax2.axhline(y=0, color='black', linestyle='-', linewidth=0.8)
        ax2.grid(axis='y', alpha=0.3)

        plt.tight_layout()
        plt.savefig(f'{save_dir}/performance_summary.png', dpi=300, bbox_inches='tight')
        print(f"Performance summary saved to {save_dir}/performance_summary.png")
        plt.close()


def print_results_table(model_names, win_matrix, elo_ratings):
    """Print formatted results table"""
    print("\n" + "="*60)
    print("TOURNAMENT RESULTS TABLE")
    print("="*60)

    # Create pandas dataframe for nice formatting
    df = pd.DataFrame(win_matrix,
                     columns=model_names,
                     index=model_names)

    print("\nWin Rate Matrix (Row vs Column):")
    print(df.to_string(float_format=lambda x: f'{x:.3f}'))

    print("\n" + "-"*60)
    print("FINAL ELO RATINGS:")
    print("-"*60)

    # Sort by ELO
    ratings_sorted = sorted(zip(model_names, elo_ratings), key=lambda x: x[1], reverse=True)

    print(f"{'Rank':<6} {'Model':<25} {'ELO Rating':<12} {'vs Baseline':<12}")
    print("-"*60)

    for rank, (name, elo) in enumerate(ratings_sorted, 1):
        diff = elo - 1500
        diff_str = f"+{int(diff)}" if diff > 0 else f"{int(diff)}"
        print(f"{rank:<6} {name:<25} {int(elo):<12} {diff_str:<12}")

    print("="*60)


def main():
    """Main evaluation pipeline"""
    print("="*60)
    print("CHESS BOT EVALUATION - ELO TOURNAMENT")
    print("="*60)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}\n")

    # Load models
    print("Loading trained models...")
    models = []
    model_names = [
        "Supervised Learning",
        "Self-Play RL",
        "Curriculum RL"
    ]
    model_paths = [
        'checkpoints/model_sl.pth',
        'checkpoints/model_sl_rl.pth',
        'checkpoints/model_curriculum.pth'
    ]

    for name, path in zip(model_names, model_paths):
        try:
            model = ChessNet(num_blocks=4, num_channels=128).to(device)
            model.load_state_dict(torch.load(path, map_location=device))
            model.eval()
            models.append(model)
            print(f"  ✓ Loaded {name}")
        except Exception as e:
            print(f"  ✗ Failed to load {name}: {e}")
            print(f"    Please train models first by running: python train.py")
            return

    if len(models) != 3:
        print("\nError: Not all models loaded. Please train all models first.")
        return

    # MCTS flags - use MCTS for RL models to show their full strength
    use_mcts_flags = [False, True, True]
    print(f"\nMCTS usage: {[f'{name}: {flag}' for name, flag in zip(model_names, use_mcts_flags)]}")

    # Create evaluator
    evaluator = ChessEvaluator(device=device)

    # Run tournament
    print("\nStarting tournament...")
    print(f"Games per matchup: 50 (25 as white, 25 as black)")
    print(f"MCTS simulations: 100")

    win_matrix, draw_matrix, results = evaluator.run_tournament(
        models=models,
        model_names=model_names,
        use_mcts_flags=use_mcts_flags,
        num_games=50,
        mcts_sims=100
    )

    # Calculate ELO
    print("\nCalculating ELO ratings...")
    elo_ratings = evaluator.calculate_elo(win_matrix)

    # Print results
    print_results_table(model_names, win_matrix, elo_ratings)

    # Visualize
    print("\nGenerating visualizations...")
    evaluator.visualize_results(win_matrix, model_names, elo_ratings)

    # Save detailed results
    results_df = pd.DataFrame(results)
    results_df.to_csv('logs/detailed_results.csv', index=False)
    print("Detailed results saved to logs/detailed_results.csv")

    print("\n" + "="*60)
    print("EVALUATION COMPLETE!")
    print("="*60)
    print("\nGenerated files:")
    print("  - logs/win_matrix.png")
    print("  - logs/elo_ratings.png")
    print("  - logs/performance_summary.png")
    print("  - logs/detailed_results.csv")


if __name__ == "__main__":
    main()
