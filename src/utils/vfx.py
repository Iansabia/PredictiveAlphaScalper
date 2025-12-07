"""
Visual effects and sound effects for terminal trading display.
"""
import os
import sys
from typing import Optional

# ANSI color codes
class Colors:
    RESET = '\033[0m'
    BOLD = '\033[1m'
    DIM = '\033[2m'

    # Foreground colors
    BLACK = '\033[30m'
    RED = '\033[31m'
    GREEN = '\033[32m'
    YELLOW = '\033[33m'
    BLUE = '\033[34m'
    MAGENTA = '\033[35m'
    CYAN = '\033[36m'
    WHITE = '\033[37m'

    # Bright foreground colors
    BRIGHT_BLACK = '\033[90m'
    BRIGHT_RED = '\033[91m'
    BRIGHT_GREEN = '\033[92m'
    BRIGHT_YELLOW = '\033[93m'
    BRIGHT_BLUE = '\033[94m'
    BRIGHT_MAGENTA = '\033[95m'
    BRIGHT_CYAN = '\033[96m'
    BRIGHT_WHITE = '\033[97m'

    # Background colors
    BG_BLACK = '\033[40m'
    BG_RED = '\033[41m'
    BG_GREEN = '\033[42m'
    BG_YELLOW = '\033[43m'
    BG_BLUE = '\033[44m'
    BG_MAGENTA = '\033[45m'
    BG_CYAN = '\033[46m'
    BG_WHITE = '\033[47m'

def play_sound(frequency: int, duration: float = 0.1):
    """Play a beep sound (works on macOS/Linux)."""
    try:
        # macOS
        if sys.platform == 'darwin':
            os.system(f'afplay /System/Library/Sounds/Tink.aiff 2>/dev/null &')
        # Linux
        elif sys.platform.startswith('linux'):
            os.system(f'beep -f {frequency} -l {int(duration*1000)} 2>/dev/null &')
    except:
        pass

def play_win_sound():
    """Play sound for winning trade."""
    try:
        if sys.platform == 'darwin':
            os.system('afplay /System/Library/Sounds/Glass.aiff 2>/dev/null &')
    except:
        pass

def play_loss_sound():
    """Play sound for losing trade."""
    try:
        if sys.platform == 'darwin':
            os.system('afplay /System/Library/Sounds/Basso.aiff 2>/dev/null &')
    except:
        pass

def play_entry_sound():
    """Play sound for trade entry."""
    try:
        if sys.platform == 'darwin':
            os.system('afplay /System/Library/Sounds/Tink.aiff 2>/dev/null &')
    except:
        pass

def clear_screen():
    """Clear terminal screen."""
    os.system('clear' if os.name != 'nt' else 'cls')

def print_banner():
    """Print cool ASCII art banner."""
    banner = f"""
{Colors.BRIGHT_CYAN}╔══════════════════════════════════════════════════════════════════╗
║                                                                  ║
║   {Colors.BRIGHT_YELLOW}█████╗ ██╗     ██████╗ ██╗  ██╗ █████╗     ███████╗ ██████╗{Colors.BRIGHT_CYAN}    ║
║  {Colors.BRIGHT_YELLOW}██╔══██╗██║     ██╔══██╗██║  ██║██╔══██╗    ██╔════╝██╔════╝{Colors.BRIGHT_CYAN}    ║
║  {Colors.BRIGHT_YELLOW}███████║██║     ██████╔╝███████║███████║    ███████╗██║     {Colors.BRIGHT_CYAN}    ║
║  {Colors.BRIGHT_YELLOW}██╔══██║██║     ██╔═══╝ ██╔══██║██╔══██║    ╚════██║██║     {Colors.BRIGHT_CYAN}    ║
║  {Colors.BRIGHT_YELLOW}██║  ██║███████╗██║     ██║  ██║██║  ██║    ███████║╚██████╗{Colors.BRIGHT_CYAN}    ║
║  {Colors.BRIGHT_YELLOW}╚═╝  ╚═╝╚══════╝╚═╝     ╚═╝  ╚═╝╚═╝  ╚═╝    ╚══════╝ ╚═════╝{Colors.BRIGHT_CYAN}    ║
║                                                                  ║
║              {Colors.BRIGHT_MAGENTA}🚀 AGGRESSIVE MACD SCALPING BOT 🚀{Colors.BRIGHT_CYAN}                ║
║                                                                  ║
╚══════════════════════════════════════════════════════════════════╝{Colors.RESET}
"""
    print(banner)

def print_account_status(equity: float, daily_pnl: float, symbol: str):
    """Print account status box."""
    color = Colors.BRIGHT_GREEN if daily_pnl >= 0 else Colors.BRIGHT_RED
    pnl_symbol = "+" if daily_pnl >= 0 else ""

    print(f"\n{Colors.BRIGHT_CYAN}┌────────────────────────────────────────────────────────────┐{Colors.RESET}")
    print(f"{Colors.BRIGHT_CYAN}│{Colors.RESET} {Colors.BOLD}Trading: {Colors.BRIGHT_YELLOW}{symbol:<10}{Colors.RESET} {Colors.BRIGHT_CYAN}│{Colors.RESET} {Colors.BOLD}Equity: {Colors.BRIGHT_GREEN}${equity:>10,.2f}{Colors.RESET} {Colors.BRIGHT_CYAN}│{Colors.RESET}")
    print(f"{Colors.BRIGHT_CYAN}│{Colors.RESET} {Colors.BOLD}Daily P&L: {color}{pnl_symbol}${daily_pnl:>8,.2f}{Colors.RESET} {Colors.BRIGHT_CYAN}│{Colors.RESET}                              {Colors.BRIGHT_CYAN}│{Colors.RESET}")
    print(f"{Colors.BRIGHT_CYAN}└────────────────────────────────────────────────────────────┘{Colors.RESET}\n")

def print_long_entry(symbol: str, price: float, qty: float, stop_loss: float):
    """Print long entry with VFX."""
    play_entry_sound()
    print(f"\n{Colors.BG_GREEN}{Colors.BLACK}{'═'*60}{Colors.RESET}")
    print(f"{Colors.BRIGHT_GREEN}{Colors.BOLD}🟢 LONG ENTRY 🟢{Colors.RESET}")
    print(f"{Colors.BG_GREEN}{Colors.BLACK}{'═'*60}{Colors.RESET}")
    print(f"{Colors.BRIGHT_WHITE}Symbol:    {Colors.BRIGHT_CYAN}{symbol}{Colors.RESET}")
    print(f"{Colors.BRIGHT_WHITE}Price:     {Colors.BRIGHT_GREEN}${price:,.2f}{Colors.RESET}")
    print(f"{Colors.BRIGHT_WHITE}Quantity:  {Colors.BRIGHT_YELLOW}{qty:.4f}{Colors.RESET}")
    print(f"{Colors.BRIGHT_WHITE}Stop Loss: {Colors.BRIGHT_RED}${stop_loss:,.2f}{Colors.RESET}")
    print(f"{Colors.BG_GREEN}{Colors.BLACK}{'═'*60}{Colors.RESET}\n")

def print_short_entry(symbol: str, price: float, qty: float, stop_loss: float):
    """Print short entry with VFX."""
    play_entry_sound()
    print(f"\n{Colors.BG_RED}{Colors.WHITE}{'═'*60}{Colors.RESET}")
    print(f"{Colors.BRIGHT_RED}{Colors.BOLD}🔴 SHORT ENTRY 🔴{Colors.RESET}")
    print(f"{Colors.BG_RED}{Colors.WHITE}{'═'*60}{Colors.RESET}")
    print(f"{Colors.BRIGHT_WHITE}Symbol:    {Colors.BRIGHT_CYAN}{symbol}{Colors.RESET}")
    print(f"{Colors.BRIGHT_WHITE}Price:     {Colors.BRIGHT_RED}${price:,.2f}{Colors.RESET}")
    print(f"{Colors.BRIGHT_WHITE}Quantity:  {Colors.BRIGHT_YELLOW}{qty:.4f}{Colors.RESET}")
    print(f"{Colors.BRIGHT_WHITE}Stop Loss: {Colors.BRIGHT_GREEN}${stop_loss:,.2f}{Colors.RESET}")
    print(f"{Colors.BG_RED}{Colors.WHITE}{'═'*60}{Colors.RESET}\n")

def print_exit(side: str, entry_price: float, exit_price: float, pnl: float, reason: str):
    """Print exit with VFX and sound."""
    is_win = pnl > 0

    if is_win:
        play_win_sound()
        color = Colors.BRIGHT_GREEN
        bg_color = Colors.BG_GREEN
        symbol = "💰 PROFIT! 💰"
        emoji = "✅"
    else:
        play_loss_sound()
        color = Colors.BRIGHT_RED
        bg_color = Colors.BG_RED
        symbol = "📉 LOSS 📉"
        emoji = "❌"

    print(f"\n{bg_color}{Colors.BLACK}{'═'*60}{Colors.RESET}")
    print(f"{color}{Colors.BOLD}{emoji} EXIT - {symbol} {emoji}{Colors.RESET}")
    print(f"{bg_color}{Colors.BLACK}{'═'*60}{Colors.RESET}")
    print(f"{Colors.BRIGHT_WHITE}Entry:  {Colors.BRIGHT_CYAN}${entry_price:,.2f}{Colors.RESET}")
    print(f"{Colors.BRIGHT_WHITE}Exit:   {Colors.BRIGHT_CYAN}${exit_price:,.2f}{Colors.RESET}")
    print(f"{Colors.BRIGHT_WHITE}P&L:    {color}{Colors.BOLD}${pnl:+,.2f}{Colors.RESET}")
    print(f"{Colors.BRIGHT_WHITE}Reason: {Colors.BRIGHT_YELLOW}{reason}{Colors.RESET}")
    print(f"{bg_color}{Colors.BLACK}{'═'*60}{Colors.RESET}\n")

def print_status(symbol: str, price: float, position: Optional[str] = None, equity: float = 0):
    """Print current status line."""
    pos_str = f"{Colors.BRIGHT_YELLOW}{position}{Colors.RESET}" if position else f"{Colors.DIM}FLAT{Colors.RESET}"
    print(f"{Colors.BRIGHT_BLACK}[{Colors.RESET}{Colors.BRIGHT_CYAN}{symbol}{Colors.RESET}{Colors.BRIGHT_BLACK}]{Colors.RESET} "
          f"Price: {Colors.BRIGHT_WHITE}${price:,.2f}{Colors.RESET} | "
          f"Position: {pos_str} | "
          f"Equity: {Colors.BRIGHT_GREEN}${equity:,.2f}{Colors.RESET}")

def print_waiting():
    """Print waiting animation."""
    print(f"{Colors.DIM}⏳ Waiting for next candle...{Colors.RESET}", end='\r')

def print_error(message: str):
    """Print error message."""
    print(f"{Colors.BRIGHT_RED}❌ ERROR: {message}{Colors.RESET}")

def print_separator():
    """Print separator line."""
    print(f"{Colors.BRIGHT_BLACK}{'─'*60}{Colors.RESET}")

def print_dashboard(stats: dict):
    """Print live trading dashboard."""
    # Calculate win rate
    win_rate = (stats['wins'] / stats['total_trades'] * 100) if stats['total_trades'] > 0 else 0

    # Color for P&L
    pnl_color = Colors.BRIGHT_GREEN if stats['session_pnl'] >= 0 else Colors.BRIGHT_RED
    pnl_symbol = "+" if stats['session_pnl'] >= 0 else ""

    # Session duration
    duration_mins = int(stats['session_duration'] / 60)

    print(f"\n{Colors.BRIGHT_CYAN}╔════════════════════════════════════════════════════════════════╗{Colors.RESET}")
    print(f"{Colors.BRIGHT_CYAN}║{Colors.RESET}                    {Colors.BRIGHT_YELLOW}{Colors.BOLD}📊 LIVE DASHBOARD 📊{Colors.RESET}                     {Colors.BRIGHT_CYAN}║{Colors.RESET}")
    print(f"{Colors.BRIGHT_CYAN}╠════════════════════════════════════════════════════════════════╣{Colors.RESET}")

    # Row 1: Symbol and Session Time
    print(f"{Colors.BRIGHT_CYAN}║{Colors.RESET} {Colors.BOLD}Symbol:{Colors.RESET} {Colors.BRIGHT_YELLOW}{stats['symbol']:<12}{Colors.RESET} {Colors.BRIGHT_CYAN}│{Colors.RESET} "
          f"{Colors.BOLD}Session:{Colors.RESET} {Colors.BRIGHT_WHITE}{duration_mins} mins{Colors.RESET}           {Colors.BRIGHT_CYAN}║{Colors.RESET}")

    # Row 2: Current Position
    if stats['position']:
        pos_str = f"{Colors.BRIGHT_GREEN}LONG{Colors.RESET}" if stats['position']['side'] == 'LONG' else f"{Colors.BRIGHT_RED}SHORT{Colors.RESET}"
        pos_price = f"@ ${stats['position']['entry']:,.2f}"
        pos_pnl = stats['position'].get('unrealized_pnl', 0)
        pos_pnl_color = Colors.BRIGHT_GREEN if pos_pnl >= 0 else Colors.BRIGHT_RED
        print(f"{Colors.BRIGHT_CYAN}║{Colors.RESET} {Colors.BOLD}Position:{Colors.RESET} {pos_str} {pos_price:<8} "
              f"{Colors.BRIGHT_CYAN}│{Colors.RESET} {Colors.BOLD}P&L:{Colors.RESET} {pos_pnl_color}${pos_pnl:+.2f}{Colors.RESET}      {Colors.BRIGHT_CYAN}║{Colors.RESET}")
    else:
        print(f"{Colors.BRIGHT_CYAN}║{Colors.RESET} {Colors.BOLD}Position:{Colors.RESET} {Colors.DIM}FLAT{Colors.RESET}                  "
              f"{Colors.BRIGHT_CYAN}│{Colors.RESET}                         {Colors.BRIGHT_CYAN}║{Colors.RESET}")

    print(f"{Colors.BRIGHT_CYAN}╠════════════════════════════════════════════════════════════════╣{Colors.RESET}")

    # Row 3: Account Info
    print(f"{Colors.BRIGHT_CYAN}║{Colors.RESET} {Colors.BOLD}Equity:{Colors.RESET} {Colors.BRIGHT_GREEN}${stats['equity']:>10,.2f}{Colors.RESET}  "
          f"{Colors.BRIGHT_CYAN}│{Colors.RESET} {Colors.BOLD}Session P&L:{Colors.RESET} {pnl_color}{pnl_symbol}${abs(stats['session_pnl']):>8,.2f}{Colors.RESET} {Colors.BRIGHT_CYAN}║{Colors.RESET}")

    # Row 4: Trade Stats
    print(f"{Colors.BRIGHT_CYAN}║{Colors.RESET} {Colors.BOLD}Trades:{Colors.RESET} {Colors.BRIGHT_WHITE}{stats['total_trades']:>4}{Colors.RESET}            "
          f"{Colors.BRIGHT_CYAN}│{Colors.RESET} {Colors.BOLD}Win Rate:{Colors.RESET} {Colors.BRIGHT_YELLOW}{win_rate:>5.1f}%{Colors.RESET}       {Colors.BRIGHT_CYAN}║{Colors.RESET}")

    # Row 5: Win/Loss breakdown
    print(f"{Colors.BRIGHT_CYAN}║{Colors.RESET} {Colors.BOLD}Wins:{Colors.RESET} {Colors.BRIGHT_GREEN}{stats['wins']:>3}{Colors.RESET}  "
          f"{Colors.BOLD}Losses:{Colors.RESET} {Colors.BRIGHT_RED}{stats['losses']:>3}{Colors.RESET}     "
          f"{Colors.BRIGHT_CYAN}│{Colors.RESET} {Colors.BOLD}Avg P&L:{Colors.RESET} {pnl_color}${stats['avg_pnl']:>7.2f}{Colors.RESET}   {Colors.BRIGHT_CYAN}║{Colors.RESET}")

    # Row 6: Best/Worst trade
    best_color = Colors.BRIGHT_GREEN
    worst_color = Colors.BRIGHT_RED
    print(f"{Colors.BRIGHT_CYAN}║{Colors.RESET} {Colors.BOLD}Best:{Colors.RESET} {best_color}${stats['best_trade']:>7.2f}{Colors.RESET}       "
          f"{Colors.BRIGHT_CYAN}│{Colors.RESET} {Colors.BOLD}Worst:{Colors.RESET} {worst_color}${stats['worst_trade']:>8.2f}{Colors.RESET}    {Colors.BRIGHT_CYAN}║{Colors.RESET}")

    print(f"{Colors.BRIGHT_CYAN}╚════════════════════════════════════════════════════════════════╝{Colors.RESET}\n")
