"""Run a full evaluation across the saved models."""
import torch
import numpy as np
import os
from evaluation_improved import ImprovedChessEvaluator, print_results_table
from chess_net import ChessNet


def main():
    """Evaluate all 4 trained models"""
    print("="*60)
    print("COMPLETE EVALUATION - 4 TRAINING METHODS")
    print("="*60)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}\n")

    # =====================================================
    # Load Models
    # =====================================================
    print("Loading trained models...")

    model_configs = [
        ("Supervised Learning", "checkpoints/model_sl.pth", False),
        ("Self-Play RL", "checkpoints/model_sl_rl.pth", True),
        ("Curriculum RL", "checkpoints/model_curriculum.pth", True),
        ("Stockfish-Guided", "checkpoints/model_stockfish.pth", False),
    ]

    models = []
    model_names = []
    use_mcts_flags = []

    for name, path, use_mcts in model_configs:
        if not os.path.exists(path):
            print(f"  ⚠ {name}: Not found at {path}, skipping...")
            continue

        try:
            model = ChessNet(num_blocks=4, num_channels=128).to(device)
            model.load_state_dict(torch.load(path, map_location=device))
            model.eval()
            models.append(model)
            model_names.append(name)
            use_mcts_flags.append(use_mcts)
            print(f"  ✓ Loaded {name}")
        except Exception as e:
            print(f"  ✗ Failed to load {name}: {e}")

    if len(models) < 2:
        print("\n✗ Error: Need at least 2 models for comparison")
        print("Please train models first: python train_all_methods.py")
        return

    print(f"\n✓ Loaded {len(models)} models for evaluation")

    # =====================================================
    # MCTS Configuration
    # =====================================================
    print("\nMCTS configuration:")
    for name, flag in zip(model_names, use_mcts_flags):
        print(f"  {name}: {'MCTS enabled (100 sims)' if flag else 'Network policy only'}")

    print("\nRationale:")
    print("  • RL models use MCTS to show full strength")
    print("  • Supervised & Stockfish-guided use network only")
    print("  • This tests learned policy quality directly")

    # =====================================================
    # Run Tournament
    # =====================================================
    evaluator = ImprovedChessEvaluator(device=device)

    print("\n" + "="*60)
    print("TOURNAMENT SETTINGS")
    print("="*60)
    print(f"Models competing: {len(models)}")
    print(f"Games per matchup: 50 (25 white, 25 black)")
    print(f"MCTS simulations: 100 (when enabled)")
    print(f"Max moves per game: 80")
    print(f"Material adjudication: ±3 points")
    print(f"Draw detection: Threefold repetition")
    print("="*60)

    win_matrix, draw_matrix, results = evaluator.run_tournament(
        models=models,
        model_names=model_names,
        use_mcts_flags=use_mcts_flags,
        num_games=50,
        mcts_sims=100
    )

    # =====================================================
    # Calculate ELO
    # =====================================================
    print("\n" + "="*60)
    print("CALCULATING ELO RATINGS")
    print("="*60)

    elo_ratings = evaluator.calculate_elo(win_matrix)

    # =====================================================
    # Display Results
    # =====================================================
    print_results_table(model_names, win_matrix, elo_ratings)

    # =====================================================
    # Analyze Stockfish-Guided Performance
    # =====================================================
    if "Stockfish-Guided" in model_names:
        sf_idx = model_names.index("Stockfish-Guided")
        sf_elo = elo_ratings[sf_idx]

        print("\n" + "="*60)
        print("STOCKFISH-GUIDED ANALYSIS")
        print("="*60)

        # Compare with other methods
        comparisons = []
        for i, name in enumerate(model_names):
            if i != sf_idx:
                elo_diff = sf_elo - elo_ratings[i]
                win_rate = win_matrix[sf_idx, i]
                comparisons.append({
                    'name': name,
                    'elo_diff': elo_diff,
                    'win_rate': win_rate
                })

        print("\nStockfish-Guided vs Others:")
        for comp in sorted(comparisons, key=lambda x: x['elo_diff'], reverse=True):
            print(f"  vs {comp['name']:<20}: "
                  f"ELO {comp['elo_diff']:+4.0f}  "
                  f"Win Rate {comp['win_rate']*100:5.1f}%")

        print("\nKey Insights:")
        avg_elo_diff = np.mean([c['elo_diff'] for c in comparisons])
        if avg_elo_diff > 30:
            print(f"  ✓ Stockfish guidance provides strong advantage (+{avg_elo_diff:.0f} ELO)")
        elif avg_elo_diff > 0:
            print(f"  • Stockfish guidance provides moderate advantage (+{avg_elo_diff:.0f} ELO)")
        else:
            print(f"  ⚠ Stockfish guidance underperforms ({avg_elo_diff:.0f} ELO)")
            print("    Possible reasons: limited training, policy-value mismatch")

    # =====================================================
    # Visualizations
    # =====================================================
    print("\n" + "="*60)
    print("GENERATING VISUALIZATIONS")
    print("="*60)

    evaluator.visualize_results(
        win_matrix,
        model_names,
        elo_ratings,
        save_dir='logs'
    )

    # =====================================================
    # Save Results
    # =====================================================
    import pandas as pd
    results_df = pd.DataFrame(results)
    results_df.to_csv('logs/tournament_results_complete.csv', index=False)
    print("\nDetailed results saved to logs/tournament_results_complete.csv")

    # =====================================================
    # Final Summary
    # =====================================================
    print("\n" + "="*60)
    print("EVALUATION COMPLETE!")
    print("="*60)

    # Rank by ELO
    rankings = sorted(zip(model_names, elo_ratings), key=lambda x: x[1], reverse=True)

    print("\nFINAL RANKINGS:")
    for rank, (name, elo) in enumerate(rankings, 1):
        medal = "🥇" if rank == 1 else "🥈" if rank == 2 else "🥉" if rank == 3 else "  "
        diff = elo - 1500
        print(f"{medal} {rank}. {name:<25} {int(elo)} ELO ({diff:+.0f})")

    print("\n" + "="*60)
    print("GENERATED FILES:")
    print("="*60)
    print("Visualizations:")
    print("  ✓ logs/win_matrix_improved.png")
    print("  ✓ logs/elo_ratings_improved.png")
    print("  ✓ logs/performance_summary_improved.png")
    print("\nData:")
    print("  ✓ logs/tournament_results_complete.csv")

    print("\n" + "="*60)
    print("KEY FINDINGS")
    print("="*60)

    best_model = rankings[0][0]
    best_elo = rankings[0][1]
    worst_elo = rankings[-1][1]
    elo_spread = best_elo - worst_elo

    print(f"\nBest performing method: {best_model}")
    print(f"ELO spread: {elo_spread:.0f} points ({worst_elo:.0f} - {best_elo:.0f})")
    print(f"Number of models: {len(models)}")

    # Method-specific insights
    if "Stockfish-Guided" in model_names and "Self-Play RL" in model_names:
        sf_idx = model_names.index("Stockfish-Guided")
        rl_idx = model_names.index("Self-Play RL")

        print("\nComparison: Stockfish-Guided vs Self-Play RL")
        if sf_idx < rl_idx in [i for i, _ in rankings]:
            sf_rank = next(i for i, (n, _) in enumerate(rankings, 1) if n == "Stockfish-Guided")
            rl_rank = next(i for i, (n, _) in enumerate(rankings, 1) if n == "Self-Play RL")
            print(f"  • Stockfish-Guided: Rank {sf_rank}")
            print(f"  • Self-Play RL: Rank {rl_rank}")

            if sf_rank < rl_rank:
                print(f"  → External critic (Stockfish) outperforms self-play!")
            else:
                print(f"  → Self-play outperforms external critic")

    print("="*60)


if __name__ == "__main__":
    main()
