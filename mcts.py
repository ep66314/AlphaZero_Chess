"""MCTS utilities for choosing moves with a policy/value net."""
import math
import numpy as np
import chess
import torch
from chess_net import board_to_tensor, move_to_index


class MCTSNode:
    """Node in the MCTS tree"""
    def __init__(self, board, parent=None, move=None, prior=0):
        self.board = board.copy()
        self.parent = parent
        self.move = move
        self.prior = prior
        self.children = []
        self.visit_count = 0
        self.value_sum = 0

    def value(self):
        """Average value of this node"""
        return self.value_sum / self.visit_count if self.visit_count > 0 else 0

    def ucb_score(self, c_puct=1.4):
        """Upper confidence bound for trees"""
        if self.parent is None:
            return 0

        exploitation = self.value()
        exploration = c_puct * self.prior * math.sqrt(self.parent.visit_count) / (1 + self.visit_count)
        return exploitation + exploration

    def select_child(self):
        """Select child with highest UCB score"""
        return max(self.children, key=lambda child: child.ucb_score())

    def expand(self, policy_probs):
        """Expand node by adding children for all legal moves"""
        legal_moves = list(self.board.legal_moves)

        # Get priors for legal moves
        move_priors = []
        for move in legal_moves:
            move_index = move_to_index(move)
            prior = policy_probs[move_index] if move_index < len(policy_probs) else 1e-8
            move_priors.append(prior)

        # Normalize priors
        if sum(move_priors) > 0:
            move_priors = [p / sum(move_priors) for p in move_priors]
        else:
            move_priors = [1.0 / len(legal_moves)] * len(legal_moves)

        # Create child nodes
        for move, prior in zip(legal_moves, move_priors):
            child_board = self.board.copy()
            child_board.push(move)
            self.children.append(MCTSNode(child_board, parent=self, move=move, prior=prior))

    def backpropagate(self, value):
        """Backpropagate value up the tree"""
        self.visit_count += 1
        self.value_sum += value
        if self.parent:
            self.parent.backpropagate(-value)  # Negate for opponent


def mcts_search(board, model, num_simulations=50, temperature=1.0, device='cpu'):
    """
    Run MCTS and return move and search statistics

    Args:
        board: Current chess position
        model: Neural network
        num_simulations: Number of MCTS simulations (reduced for speed)
        temperature: Temperature for move selection (1.0 = stochastic, 0 = deterministic)
        device: torch device

    Returns:
        move: Selected move
        policy_target: Visit count distribution (for training)
    """
    root = MCTSNode(board)
    model.eval()

    # Get initial policy and expand root
    with torch.no_grad():
        tensor = torch.tensor(board_to_tensor(board), dtype=torch.float32).unsqueeze(0).to(device)
        policy_logits, _ = model(tensor)
        policy_probs = torch.softmax(policy_logits, dim=1).cpu().numpy()[0]

    root.expand(policy_probs)

    # Run simulations
    for _ in range(num_simulations):
        node = root

        # Selection: traverse tree
        while node.children and not node.board.is_game_over():
            node = node.select_child()

        # Expansion and evaluation
        if not node.board.is_game_over():
            with torch.no_grad():
                tensor = torch.tensor(board_to_tensor(node.board), dtype=torch.float32).unsqueeze(0).to(device)
                policy_logits, value = model(tensor)
                policy_probs = torch.softmax(policy_logits, dim=1).cpu().numpy()[0]
                value = value.item()

            node.expand(policy_probs)
            node.backpropagate(value)
        else:
            # Terminal node
            result = node.board.result()
            if result == "1-0":
                value = 1
            elif result == "0-1":
                value = -1
            else:
                value = 0
            node.backpropagate(value)

    # Select move based on visit counts
    visit_counts = np.array([child.visit_count for child in root.children])

    # Create policy target (visit count distribution)
    policy_target = np.zeros(4096, dtype=np.float32)
    for child in root.children:
        move_idx = move_to_index(child.move)
        if move_idx < 4096:
            policy_target[move_idx] = child.visit_count

    if policy_target.sum() > 0:
        policy_target /= policy_target.sum()

    # Select move
    if temperature == 0:
        # Deterministic: most visited
        best_child_index = np.argmax(visit_counts)
    else:
        # Stochastic: sample proportional to visits^(1/temp)
        visit_probs = visit_counts ** (1 / temperature)
        if visit_probs.sum() > 0:
            visit_probs /= visit_probs.sum()
            best_child_index = np.random.choice(len(visit_counts), p=visit_probs)
        else:
            best_child_index = np.random.choice(len(visit_counts))

    return root.children[best_child_index].move, policy_target


def select_move_network_only(board, model, device='cpu', temperature=0):
    """
    Select move using network policy only (no MCTS)
    Faster for supervised learning and evaluation
    """
    model.eval()
    with torch.no_grad():
        tensor = torch.tensor(board_to_tensor(board), dtype=torch.float32).unsqueeze(0).to(device)
        policy_logits, _ = model(tensor)
        policy_probs = torch.softmax(policy_logits, dim=1).cpu().numpy()[0]

    # Mask illegal moves
    legal_moves = list(board.legal_moves)
    legal_indices = [move_to_index(m) for m in legal_moves]
    legal_probs = np.array([policy_probs[i] if i < len(policy_probs) else 0 for i in legal_indices])

    if legal_probs.sum() > 0:
        legal_probs /= legal_probs.sum()
    else:
        legal_probs = np.ones(len(legal_moves)) / len(legal_moves)

    # Select move
    if temperature == 0:
        move = legal_moves[np.argmax(legal_probs)]
    else:
        move = np.random.choice(legal_moves, p=legal_probs)

    return move
