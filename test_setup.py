"""Quick environment sanity checks before training."""
import sys

def test_imports():
    """Test all required imports"""
    print("Testing imports...")
    try:
        import torch
        print(f"  ✓ PyTorch {torch.__version__}")

        import numpy as np
        print(f"  ✓ NumPy {np.__version__}")

        import chess
        print(f"  ✓ python-chess {chess.__version__}")

        import matplotlib
        print(f"  ✓ Matplotlib {matplotlib.__version__}")

        import seaborn
        print(f"  ✓ Seaborn {seaborn.__version__}")

        import pandas
        print(f"  ✓ Pandas {pandas.__version__}")

        import tqdm
        print(f"  ✓ tqdm {tqdm.__version__}")

        return True
    except ImportError as e:
        print(f"  ✗ Import failed: {e}")
        print("\nPlease install missing packages:")
        print("  pip install -r requirements.txt")
        return False


def test_cuda():
    """Test CUDA availability"""
    print("\nTesting CUDA...")
    import torch

    if torch.cuda.is_available():
        print(f"  ✓ CUDA available")
        print(f"  ✓ GPU: {torch.cuda.get_device_name(0)}")
        mem_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
        print(f"  ✓ VRAM: {mem_gb:.2f} GB")

        # Test tensor allocation
        try:
            test_tensor = torch.randn(1000, 1000).cuda()
            del test_tensor
            torch.cuda.empty_cache()
            print(f"  ✓ GPU tensor allocation successful")
            return True
        except Exception as e:
            print(f"  ✗ GPU allocation failed: {e}")
            return False
    else:
        print(f"  ⚠ CUDA not available, will use CPU")
        print(f"  (Training will be much slower on CPU)")
        return True


def test_chess_net():
    """Test chess network creation"""
    print("\nTesting chess network...")
    try:
        from chess_net import ChessNet, board_to_tensor, move_to_index
        import torch
        import chess

        # Create model
        model = ChessNet(num_blocks=2, num_channels=64)
        print(f"  ✓ Model created")

        # Test forward pass
        board = chess.Board()
        state = board_to_tensor(board)
        state_tensor = torch.tensor(state).unsqueeze(0)

        policy, value = model(state_tensor)
        print(f"  ✓ Forward pass successful")
        print(f"    Policy shape: {policy.shape}")
        print(f"    Value shape: {value.shape}")

        # Test move conversion
        move = list(board.legal_moves)[0]
        idx = move_to_index(move)
        print(f"  ✓ Move encoding successful")

        return True
    except Exception as e:
        print(f"  ✗ Chess network test failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_mcts():
    """Test MCTS implementation"""
    print("\nTesting MCTS...")
    try:
        from chess_net import ChessNet
        from mcts import mcts_search
        import chess
        import torch

        model = ChessNet(num_blocks=2, num_channels=64)
        board = chess.Board()

        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        model = model.to(device)

        move, policy_target = mcts_search(
            board, model,
            num_simulations=10,  # Very few for quick test
            temperature=1.0,
            device=device
        )

        print(f"  ✓ MCTS search successful")
        print(f"    Selected move: {move}")
        print(f"    Policy target shape: {policy_target.shape}")

        return True
    except Exception as e:
        print(f"  ✗ MCTS test failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_data_utils():
    """Test data generation"""
    print("\nTesting data generation...")
    try:
        from data_utils import load_training_data, generate_random_opening_position
        import chess

        # Test opening generation
        board = generate_random_opening_position(max_moves=5)
        print(f"  ✓ Opening position generation successful")

        # Test data loading (small sample)
        data = load_training_data(num_games=10, use_sample=True)
        print(f"  ✓ Training data generation successful")
        print(f"    Generated {len(data)} examples")

        if data:
            sample = data[0]
            print(f"    State shape: {sample['state'].shape}")
            print(f"    Policy shape: {sample['policy'].shape}")
            print(f"    Value: {sample['value']}")

        return True
    except Exception as e:
        print(f"  ✗ Data generation test failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def estimate_training_time():
    """Estimate training time"""
    print("\nEstimating training time...")
    import torch

    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    if device == 'cuda':
        print(f"  With GPU ({torch.cuda.get_device_name(0)}):")
        print(f"    Supervised Learning: ~10-15 minutes")
        print(f"    Self-Play RL: ~1-2 hours")
        print(f"    Curriculum RL: ~1-2 hours")
        print(f"    Total: ~2.5-4 hours")
    else:
        print(f"  With CPU:")
        print(f"    ⚠ WARNING: Training will be VERY slow on CPU")
        print(f"    Supervised Learning: ~1-2 hours")
        print(f"    Self-Play RL: ~10-20 hours")
        print(f"    Curriculum RL: ~10-20 hours")
        print(f"    Total: ~20-40 hours")
        print(f"\n  Recommendation: Use GPU for practical training times")


def main():
    """Run all tests"""
    print("="*60)
    print("CHESS BOT PROJECT - SYSTEM TEST")
    print("="*60)

    all_passed = True

    # Run tests
    all_passed &= test_imports()
    all_passed &= test_cuda()
    all_passed &= test_chess_net()
    all_passed &= test_mcts()
    all_passed &= test_data_utils()

    # Estimate time
    estimate_training_time()

    print("\n" + "="*60)
    if all_passed:
        print("✓ ALL TESTS PASSED")
        print("="*60)
        print("\nYou're ready to start training!")
        print("\nNext steps:")
        print("  1. Train models:     python train.py")
        print("  2. Evaluate models:  python evaluation.py")
        print("\nNote: Training will take 2-4 hours on GPU, much longer on CPU")
    else:
        print("✗ SOME TESTS FAILED")
        print("="*60)
        print("\nPlease fix the errors above before training.")
        print("Check README.md for troubleshooting help.")
        sys.exit(1)


if __name__ == "__main__":
    main()
