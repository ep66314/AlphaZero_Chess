"""Data helpers for generating/reading chess training examples."""
import chess
import chess.pgn
import numpy as np
import torch
from chess_net import board_to_tensor, move_to_index
import io
import random


def generate_random_opening_position(max_moves=10):
    """
    Generate a random chess position by playing random legal moves
    Used for curriculum learning starting positions
    """
    board = chess.Board()
    num_moves = random.randint(0, max_moves)

    for _ in range(num_moves):
        if board.is_game_over():
            break
        legal_moves = list(board.legal_moves)
        move = random.choice(legal_moves)
        board.push(move)

    return board


def create_synthetic_training_data(num_games=1000):
    """
    Create synthetic training data from random self-play
    Used as baseline when no PGN database is available
    """
    training_data = []

    for game_idx in range(num_games):
        board = chess.Board()
        game_positions = []

        # Play random game
        while not board.is_game_over() and len(game_positions) < 100:
            state = board_to_tensor(board)
            legal_moves = list(board.legal_moves)

            # Random move selection
            move = random.choice(legal_moves)

            # Create policy target (one-hot for the chosen move)
            policy_target = np.zeros(4096, dtype=np.float32)
            move_idx = move_to_index(move)
            if move_idx < 4096:
                policy_target[move_idx] = 1.0

            game_positions.append((state, policy_target))
            board.push(move)

        # Get game result
        result = board.result()
        if result == "1-0":
            winner = 1
        elif result == "0-1":
            winner = -1
        else:
            winner = 0

        # Add positions with game outcome
        for idx, (state, policy) in enumerate(game_positions):
            # Alternate perspective based on move number
            value = winner if idx % 2 == 0 else -winner
            training_data.append({
                'state': state,
                'policy': policy,
                'value': value
            })

        if (game_idx + 1) % 100 == 0:
            print(f"Generated {game_idx + 1}/{num_games} games")

    return training_data


def parse_pgn_games(pgn_text, max_games=1000):
    """
    Parse PGN format chess games and extract training data

    Args:
        pgn_text: String containing PGN games
        max_games: Maximum number of games to parse

    Returns:
        List of training examples
    """
    training_data = []
    pgn = io.StringIO(pgn_text)

    games_parsed = 0
    while games_parsed < max_games:
        game = chess.pgn.read_game(pgn)
        if game is None:
            break

        # Get game result
        result = game.headers.get("Result", "*")
        if result == "1-0":
            winner = 1
        elif result == "0-1":
            winner = -1
        elif result == "1/2-1/2":
            winner = 0
        else:
            continue  # Skip games without result

        # Extract positions and moves
        board = game.board()
        game_positions = []

        for move_num, move in enumerate(game.mainline_moves()):
            if board.is_game_over():
                break

            # Get board state
            state = board_to_tensor(board)

            # Create policy target (one-hot for the move played)
            policy_target = np.zeros(4096, dtype=np.float32)
            move_idx = move_to_index(move)
            if move_idx < 4096:
                policy_target[move_idx] = 1.0

            game_positions.append((state, policy_target, move_num))
            board.push(move)

        # Add positions with game outcome
        for state, policy, move_num in game_positions:
            # Flip value based on whose turn it is
            value = winner if move_num % 2 == 0 else -winner
            training_data.append({
                'state': state,
                'policy': policy,
                'value': value
            })

        games_parsed += 1
        if games_parsed % 100 == 0:
            print(f"Parsed {games_parsed}/{max_games} games")

    return training_data


# Sample PGN games for demonstration (subset of real games)
SAMPLE_PGN = """
[Event "Rated Blitz game"]
[Result "1-0"]

1. e4 e5 2. Nf3 Nc6 3. Bb5 a6 4. Ba4 Nf6 5. O-O Be7 6. Re1 b5 7. Bb3 d6
8. c3 O-O 9. h3 Nb8 10. d4 Nbd7 11. Nbd2 Bb7 12. Bc2 Re8 13. Nf1 Bf8
14. Ng3 g6 15. a4 c5 16. d5 c4 17. Bg5 Qc7 18. Qd2 Nc5 19. Bh6 Bxh6
20. Qxh6 Qd7 21. axb5 axb5 22. Rxa8 Rxa8 23. Nh4 Kh8 24. Nhf5 gxf5
25. Nxf5 Rg8 26. Qxh7# 1-0

[Event "Rated Blitz game"]
[Result "0-1"]

1. d4 Nf6 2. c4 e6 3. Nc3 Bb4 4. Qc2 O-O 5. a3 Bxc3+ 6. Qxc3 b6 7. Bg5 Bb7
8. f3 d5 9. cxd5 Nxd5 10. Qd2 Nd7 11. e4 Nf4 12. Bxf4 Qh4+ 13. g3 Qxf4
14. gxf4 Nf6 15. Bd3 Rad8 16. Ne2 Rd7 17. Qc3 Rfd8 18. O-O-O c5 19. dxc5 Rxd3
20. Rxd3 Rxd3 21. Kb1 bxc5 22. Rc1 Nd7 23. Qxc5 Nxc5 24. Rxc5 Rd1+ 25. Ka2 Rd2
26. Rb5 Ba6 27. Rb3 Rxe2 0-1

[Event "Rated Blitz game"]
[Result "1-0"]

1. e4 c5 2. Nf3 d6 3. d4 cxd4 4. Nxd4 Nf6 5. Nc3 a6 6. Be3 e5 7. Nb3 Be6
8. f3 Be7 9. Qd2 O-O 10. O-O-O Nbd7 11. g4 b5 12. g5 b4 13. Ne2 Ne8 14. f4 a5
15. f5 Bc4 16. Nbd4 exd4 17. Nxd4 a4 18. Kb1 Qa5 19. Qf2 Rc8 20. Bd3 Bxd3
21. Rxd3 Nc5 22. Rdd1 Ne4 23. Qg2 Qc7 24. Nf3 Nc5 25. Nd4 Qb7 26. Rhf1 Rc7
27. Bxc5 Rxc5 28. Qxb7 1-0
"""


def load_training_data(num_games=500, use_sample=True):
    """
    Load or generate training data

    Args:
        num_games: Number of games to use
        use_sample: If True, use sample PGN; otherwise generate synthetic data

    Returns:
        List of training examples
    """
    if use_sample:
        print(f"Parsing sample PGN games (limited dataset for quick training)...")
        data = parse_pgn_games(SAMPLE_PGN, max_games=10)

        # Augment with synthetic data to reach target size
        if len(data) < num_games:
            print(f"Augmenting with synthetic games to reach {num_games} examples...")
            synthetic = create_synthetic_training_data(num_games - len(data))
            data.extend(synthetic)
    else:
        print(f"Generating {num_games} synthetic training games...")
        data = create_synthetic_training_data(num_games)

    return data


if __name__ == "__main__":
    # Test data generation
    print("Testing data generation...")
    data = load_training_data(num_games=100, use_sample=True)
    print(f"Generated {len(data)} training examples")

    # Print sample
    if data:
        sample = data[0]
        print(f"Sample state shape: {sample['state'].shape}")
        print(f"Sample policy shape: {sample['policy'].shape}")
        print(f"Sample value: {sample['value']}")
