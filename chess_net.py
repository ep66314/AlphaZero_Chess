"""Small CNN policy/value network plus board/move helpers."""
import torch
import torch.nn as nn
import torch.nn.functional as F
import chess
import numpy as np


class ResidualBlock(nn.Module):
    """Residual block with batch normalization"""
    def __init__(self, channels):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1)
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1)
        self.bn2 = nn.BatchNorm2d(channels)

    def forward(self, x):
        residual = x
        x = F.relu(self.bn1(self.conv1(x)))
        x = self.bn2(self.conv2(x))
        return F.relu(x + residual)


class ChessNet(nn.Module):
    """
    self-play chess network with policy and value heads
    Smaller architecture for GPU efficiency: 4 blocks, 128 channels
    """
    def __init__(self, num_blocks=4, num_channels=128):
        super().__init__()
        # Input: 18 planes (12 pieces + 6 auxiliary)
        self.initial_conv = nn.Conv2d(18, num_channels, 3, padding=1)
        self.initial_bn = nn.BatchNorm2d(num_channels)

        # Residual tower
        self.residual_blocks = nn.ModuleList([
            ResidualBlock(num_channels) for _ in range(num_blocks)
        ])

        # Policy head: outputs move probabilities
        self.policy_conv = nn.Conv2d(num_channels, 32, 1)
        self.policy_bn = nn.BatchNorm2d(32)
        self.policy_fc = nn.Linear(32 * 8 * 8, 4096)

        # Value head: outputs position evaluation
        self.value_conv = nn.Conv2d(num_channels, 1, 1)
        self.value_bn = nn.BatchNorm2d(1)
        self.value_fc1 = nn.Linear(8 * 8, 256)
        self.value_fc2 = nn.Linear(256, 1)

    def forward(self, x):
        # Initial convolution
        x = F.relu(self.initial_bn(self.initial_conv(x)))

        # Residual tower
        for block in self.residual_blocks:
            x = block(x)

        # Policy head
        policy = F.relu(self.policy_bn(self.policy_conv(x)))
        policy = policy.view(policy.size(0), -1)
        policy = self.policy_fc(policy)

        # Value head
        value = F.relu(self.value_bn(self.value_conv(x)))
        value = value.view(value.size(0), -1)
        value = F.relu(self.value_fc1(value))
        value = torch.tanh(self.value_fc2(value))

        return policy, value


def board_to_tensor(board):
    """
    Convert chess board to 18-plane tensor representation
    Planes:
    0-5: White pieces (P, N, B, R, Q, K)
    6-11: Black pieces (P, N, B, R, Q, K)
    12: Turn (1 if white, 0 if black)
    13: White kingside castling
    14: White queenside castling
    15: Black kingside castling
    16: Black queenside castling
    17: En passant square
    """
    tensor = np.zeros((18, 8, 8), dtype=np.float32)

    piece_map = {
        chess.PAWN: 0,
        chess.KNIGHT: 1,
        chess.BISHOP: 2,
        chess.ROOK: 3,
        chess.QUEEN: 4,
        chess.KING: 5
    }

    # Piece positions
    for square in chess.SQUARES:
        piece = board.piece_at(square)
        if piece:
            rank, file = divmod(square, 8)
            plane = piece_map[piece.piece_type]
            if piece.color == chess.BLACK:
                plane += 6
            tensor[plane, rank, file] = 1

    # Auxiliary planes
    tensor[12, :, :] = 1 if board.turn == chess.WHITE else 0
    tensor[13, :, :] = 1 if board.has_kingside_castling_rights(chess.WHITE) else 0
    tensor[14, :, :] = 1 if board.has_queenside_castling_rights(chess.WHITE) else 0
    tensor[15, :, :] = 1 if board.has_kingside_castling_rights(chess.BLACK) else 0
    tensor[16, :, :] = 1 if board.has_queenside_castling_rights(chess.BLACK) else 0

    if board.ep_square:
        rank, file = divmod(board.ep_square, 8)
        tensor[17, rank, file] = 1

    return tensor


def move_to_index(move):
    """Convert chess move to flat index (0-4095)"""
    from_square = move.from_square
    to_square = move.to_square
    return from_square * 64 + to_square


def index_to_move(index, board):
    """
    Convert flat index back to chess move
    Handles promotions by checking legal moves
    """
    from_square = index // 64
    to_square = index % 64

    # Try normal move
    move = chess.Move(from_square, to_square)
    if move in board.legal_moves:
        return move

    # Try promotions
    for promotion in [chess.QUEEN, chess.ROOK, chess.BISHOP, chess.KNIGHT]:
        promoted_move = chess.Move(from_square, to_square, promotion=promotion)
        if promoted_move in board.legal_moves:
            return promoted_move

    return None


def get_legal_move_mask(board):
    """Create mask for legal moves"""
    mask = np.zeros(4096, dtype=np.float32)
    for move in board.legal_moves:
        idx = move_to_index(move)
        if idx < 4096:
            mask[idx] = 1.0
    return mask
