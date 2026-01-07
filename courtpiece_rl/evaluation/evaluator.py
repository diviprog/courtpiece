"""
Evaluation framework for Court Piece agents.

Provides tools for:
- Tournament-style evaluation
- Statistical comparison between agents
- Performance metrics and visualization
"""

import numpy as np
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass, field
from collections import defaultdict
import json
from pathlib import Path

from courtpiece_rl.environment.game_state import GameState, Player, get_partnership
from courtpiece_rl.agents.base_agent import BaseAgent
from courtpiece_rl.agents.random_agent import RandomAgent
from courtpiece_rl.agents.rule_based_agent import RuleBasedAgent


@dataclass
class MatchResult:
    """Result of a match (series of games) between two agents/teams."""
    agent1_name: str
    agent2_name: str
    agent1_wins: int
    agent2_wins: int
    total_games: int
    agent1_tricks: List[int] = field(default_factory=list)
    agent2_tricks: List[int] = field(default_factory=list)
    
    @property
    def agent1_win_rate(self) -> float:
        return self.agent1_wins / self.total_games if self.total_games > 0 else 0.0
    
    @property
    def agent2_win_rate(self) -> float:
        return self.agent2_wins / self.total_games if self.total_games > 0 else 0.0
    
    @property
    def agent1_avg_tricks(self) -> float:
        return np.mean(self.agent1_tricks) if self.agent1_tricks else 0.0
    
    @property
    def agent2_avg_tricks(self) -> float:
        return np.mean(self.agent2_tricks) if self.agent2_tricks else 0.0
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "agent1": self.agent1_name,
            "agent2": self.agent2_name,
            "agent1_wins": self.agent1_wins,
            "agent2_wins": self.agent2_wins,
            "total_games": self.total_games,
            "agent1_win_rate": self.agent1_win_rate,
            "agent2_win_rate": self.agent2_win_rate,
            "agent1_avg_tricks": self.agent1_avg_tricks,
            "agent2_avg_tricks": self.agent2_avg_tricks,
        }


class Evaluator:
    """
    Evaluates agent performance through match-ups and tournaments.
    
    Features:
    - Head-to-head match evaluation
    - Round-robin tournaments
    - Statistical significance testing
    - Performance tracking over time
    """
    
    def __init__(self, seed: Optional[int] = None):
        """
        Initialize evaluator.
        
        Args:
            seed: Random seed for game generation
        """
        self.seed = seed
        self._rng = np.random.default_rng(seed)
        self.results: List[MatchResult] = []
    
    def evaluate_match(
        self,
        agent1: BaseAgent,
        agent2: BaseAgent,
        num_games: int = 100,
        verbose: bool = False,
    ) -> MatchResult:
        """
        Evaluate a match between two agents (as partnerships).
        
        Agent1 plays as North-South, Agent2 plays as East-West.
        
        Args:
            agent1: First agent (plays NS)
            agent2: Second agent (plays EW)
            num_games: Number of games to play
            verbose: Print progress
            
        Returns:
            MatchResult with statistics
        """
        result = MatchResult(
            agent1_name=agent1.name,
            agent2_name=agent2.name,
            agent1_wins=0,
            agent2_wins=0,
            total_games=num_games,
        )
        
        for i in range(num_games):
            game_seed = self._rng.integers(0, 2**31)
            
            # Assign agents
            agents = {
                Player.NORTH: agent1,
                Player.SOUTH: agent1,
                Player.EAST: agent2,
                Player.WEST: agent2,
            }
            
            # Reset agents
            for agent in agents.values():
                agent.reset()
            
            # Play game
            game = GameState(dealer=Player.NORTH, seed=game_seed)
            
            # Trump selection
            trump_selector = game.trump_selector
            trump = agents[trump_selector].select_trump(
                list(game.hands[trump_selector].cards)
            )
            game.select_trump(trump)
            
            # Play tricks
            while not game.is_hand_complete:
                player = game.current_player
                obs = game.get_player_observation(player)
                card = agents[player].select_action(obs)
                game.play_card(player, card)
            
            # Record result
            if game.winning_partnership == 0:  # NS won
                result.agent1_wins += 1
            else:  # EW won
                result.agent2_wins += 1
            
            result.agent1_tricks.append(game.tricks_won[0])
            result.agent2_tricks.append(game.tricks_won[1])
            
            if verbose and (i + 1) % 10 == 0:
                print(f"  Game {i+1}/{num_games}: "
                      f"{result.agent1_name} {result.agent1_wins} - "
                      f"{result.agent2_wins} {result.agent2_name}")
        
        self.results.append(result)
        return result
    
    def run_tournament(
        self,
        agents: List[BaseAgent],
        games_per_match: int = 50,
        verbose: bool = True,
    ) -> Dict[str, Dict[str, Any]]:
        """
        Run a round-robin tournament between agents.
        
        Each pair of agents plays twice (once as each side).
        
        Args:
            agents: List of agents to compete
            games_per_match: Games per match-up
            verbose: Print progress
            
        Returns:
            Dict with tournament results and rankings
        """
        tournament_results = defaultdict(lambda: {
            "wins": 0,
            "losses": 0,
            "games": 0,
            "tricks_for": 0,
            "tricks_against": 0,
        })
        
        n = len(agents)
        total_matches = n * (n - 1)
        match_num = 0
        
        for i, agent1 in enumerate(agents):
            for j, agent2 in enumerate(agents):
                if i == j:
                    continue
                
                match_num += 1
                if verbose:
                    print(f"Match {match_num}/{total_matches}: "
                          f"{agent1.name} vs {agent2.name}")
                
                result = self.evaluate_match(
                    agent1, agent2,
                    num_games=games_per_match,
                    verbose=False
                )
                
                # Update standings
                tournament_results[agent1.name]["wins"] += result.agent1_wins
                tournament_results[agent1.name]["losses"] += result.agent2_wins
                tournament_results[agent1.name]["games"] += result.total_games
                tournament_results[agent1.name]["tricks_for"] += sum(result.agent1_tricks)
                tournament_results[agent1.name]["tricks_against"] += sum(result.agent2_tricks)
                
                tournament_results[agent2.name]["wins"] += result.agent2_wins
                tournament_results[agent2.name]["losses"] += result.agent1_wins
                tournament_results[agent2.name]["games"] += result.total_games
                tournament_results[agent2.name]["tricks_for"] += sum(result.agent2_tricks)
                tournament_results[agent2.name]["tricks_against"] += sum(result.agent1_tricks)
                
                if verbose:
                    print(f"  Result: {agent1.name} {result.agent1_wins} - "
                          f"{result.agent2_wins} {agent2.name}")
        
        # Calculate rankings
        rankings = []
        for name, stats in tournament_results.items():
            win_rate = stats["wins"] / stats["games"] if stats["games"] > 0 else 0
            trick_diff = stats["tricks_for"] - stats["tricks_against"]
            rankings.append({
                "name": name,
                "win_rate": win_rate,
                "wins": stats["wins"],
                "losses": stats["losses"],
                "trick_diff": trick_diff,
            })
        
        rankings.sort(key=lambda x: (-x["win_rate"], -x["trick_diff"]))
        
        return {
            "standings": dict(tournament_results),
            "rankings": rankings,
        }
    
    def print_tournament_results(self, results: Dict[str, Any]) -> None:
        """Pretty print tournament results."""
        print("\n" + "=" * 60)
        print("TOURNAMENT RESULTS")
        print("=" * 60)
        
        rankings = results["rankings"]
        
        print(f"\n{'Rank':<6}{'Agent':<20}{'Win Rate':<12}{'W-L':<12}{'Trick Diff':<12}")
        print("-" * 60)
        
        for i, r in enumerate(rankings):
            print(f"{i+1:<6}{r['name']:<20}{r['win_rate']:.1%}{'':<4}"
                  f"{r['wins']}-{r['losses']:<8}{r['trick_diff']:+d}")
    
    def save_results(self, path: str) -> None:
        """Save all results to JSON."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        
        data = {
            "matches": [r.to_dict() for r in self.results]
        }
        
        with open(path, 'w') as f:
            json.dump(data, f, indent=2)


def quick_evaluate(
    agent: BaseAgent,
    num_games: int = 100,
    seed: int = 42,
) -> Dict[str, float]:
    """
    Quick evaluation against standard baselines.
    
    Args:
        agent: Agent to evaluate
        num_games: Games per opponent
        seed: Random seed
        
    Returns:
        Dict with win rates against each baseline
    """
    evaluator = Evaluator(seed=seed)
    
    results = {}
    
    # vs Random
    random_opponent = RandomAgent(seed=seed)
    match = evaluator.evaluate_match(agent, random_opponent, num_games)
    results["vs_random"] = match.agent1_win_rate
    results["vs_random_avg_tricks"] = match.agent1_avg_tricks
    
    # vs Rule-based
    rule_opponent = RuleBasedAgent()
    match = evaluator.evaluate_match(agent, rule_opponent, num_games)
    results["vs_rule_based"] = match.agent1_win_rate
    results["vs_rule_based_avg_tricks"] = match.agent1_avg_tricks
    
    return results

