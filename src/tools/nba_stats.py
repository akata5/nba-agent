import pandas as pd
import difflib
from datetime import datetime
from langchain_core.tools import tool
from nba_api.stats.endpoints import playergamelog
from nba_api.stats.static import players

def get_current_nba_season() -> str:
    now = datetime.now()
    if now.month >= 10:
        start_year = now.year
        end_year = now.year + 1
    else:
        start_year = now.year - 1
        end_year = now.year
    
    return f"{start_year}-{str(end_year)[-2:]}"

def fetch_player_game_logs(player_id: str, season: str) -> pd.DataFrame:
    print(f"Fetching data for PlayerID: {player_id}, Season: {season}...")
    try:
        gamelog = playergamelog.PlayerGameLog(player_id=player_id, season=season)
        df = gamelog.get_data_frames()[0]
        return df
    except Exception as e:
        print(f"Error fetching data: {e}")
        return pd.DataFrame()

@tool
def fetch_player_stats(player_name: str, season: str = None) -> str:
    """
    Fetches the game logs for an NBA player.
    If the user does not mention a specific year (e.g. "in 2016"), leave the season argument empty.
    """

    # if no season provided calculate the current season
    if not season or season == "None":
        season = get_current_nba_season()
        
    # get all players
    nba_players = players.get_players()
    all_names = [p['full_name'] for p in nba_players]
    
    # try finding an exact match
    found_player = next((p for p in nba_players if p['full_name'].lower() == player_name.lower()), None)
    
    # if no exact match, use Fuzzy Search (difflib)
    if not found_player:
        # Find the closest match in the database
        close_matches = difflib.get_close_matches(player_name, all_names, n=1, cutoff=0.6)
        if close_matches:
            match_name = close_matches[0]
            print(f"   (Tool) Auto-corrected '{player_name}' to '{match_name}'")
            found_player = next((p for p in nba_players if p['full_name'] == match_name), None)

    # invalid player check
    if not found_player:
        return f"Error: Could not find player named '{player_name}'. Check spelling."

    player_id = found_player['id']
    print(f"   (Tool) Fetching stats for ID: {player_id}")

    # 5. Fetch Data
    df = fetch_player_game_logs(str(player_id), season)
    
    if df.empty:
        return f"No games found for {player_name} in {season}."
    
    # 6. Format Output
    recent_games = df.head(5)
    cols = ['GAME_DATE', 'MATCHUP', 'WL', 'PTS', 'REB', 'AST', 'STL', 'BLK', 'FG_PCT']
    
    # Only pick columns that actually exist
    available_cols = [c for c in cols if c in recent_games.columns]
    
    return recent_games[available_cols].to_markdown(index=False)