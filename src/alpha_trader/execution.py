import asyncio
import os
from typing import Dict, Any, Optional, List
from datetime import datetime
from loguru import logger
from alpaca.trading.client import TradingClient
from alpaca.trading.requests import MarketOrderRequest, LimitOrderRequest
from alpaca.trading.enums import OrderSide, TimeInForce

class AsyncExecutor:
    """
    Asynchronous Execution Engine for High-Frequency Trading.
    Non-blocking order placement and management.
    """
    def __init__(self, paper: bool = True):
        self.api_key = os.getenv('ALPACA_API_KEY')
        self.secret_key = os.getenv('ALPACA_SECRET_KEY')
        self.paper = paper
        
        # We use the sync client for now but run methods in a thread pool
        # until Alpaca provides a fully native async client in their SDK
        self.client = TradingClient(self.api_key, self.secret_key, paper=paper)
        
        logger.info(f"Initialized AsyncExecutor (Paper: {paper})")

    async def submit_order(self, request: Any, trigger_time: Optional[datetime] = None) -> Optional[Any]:
        """Submit an order asynchronously and wait for fill price"""
        try:
            loop = asyncio.get_event_loop()
            submission_start = datetime.now()

            # Run the synchronous API call in a thread to avoid blocking the loop
            order = await loop.run_in_executor(None, self.client.submit_order, request)

            # Calculate Latencies
            submit_time = (datetime.now() - submission_start).total_seconds() * 1000
            total_latency = 0.0
            if trigger_time:
                # Handle timezone naive/aware if needed, but assuming simple diff for now if generic
                try:
                    total_latency = (datetime.now() - trigger_time.replace(tzinfo=None)).total_seconds() * 1000
                except:
                    total_latency = (datetime.now() - trigger_time).total_seconds() * 1000

            # Poll for actual fill price if not immediately available (market orders)
            filled_price = None
            if order and hasattr(order, 'id'):
                order_id = order.id

                # Check if fill is already available
                if hasattr(order, 'filled_avg_price') and order.filled_avg_price:
                    filled_price = float(order.filled_avg_price)

                # Poll for fill price if not available (market orders fill quickly)
                if filled_price is None:
                    for _ in range(5):  # Try up to 5 times over ~1 second
                        await asyncio.sleep(0.2)
                        try:
                            updated_order = await loop.run_in_executor(
                                None, self.client.get_order_by_id, order_id
                            )
                            if updated_order and hasattr(updated_order, 'filled_avg_price') and updated_order.filled_avg_price:
                                filled_price = float(updated_order.filled_avg_price)
                                # Update the order object with the fill info
                                order = updated_order
                                break
                        except Exception as poll_err:
                            logger.debug(f"Polling order {order_id}: {poll_err}")

            fill_str = f" @ ${filled_price:.4f}" if filled_price else ""
            logger.info(f"⚡ ORDER: {order.symbol} {order.side}{fill_str} | API: {submit_time:.1f}ms | Tick-to-Trade: {total_latency:.1f}ms")
            return order
        except Exception as e:
            logger.error(f"Failed to submit order: {e}")
            return None

    async def get_position(self, symbol: str) -> Optional[Any]:
        """Get position asynchronously"""
        try:
            loop = asyncio.get_event_loop()
            position = await loop.run_in_executor(None, self.client.get_open_position, symbol)
            return position
        except Exception:
            return None

    async def get_position_details(self, symbol: str) -> Optional[Dict[str, Any]]:
        """
        Get position details including cost basis and current value from Alpaca.
        This is the source of truth for P&L calculations.

        Returns:
            Dict with 'qty', 'avg_entry_price', 'current_price', 'market_value',
            'cost_basis', 'unrealized_pl', 'unrealized_plpc' or None
        """
        try:
            loop = asyncio.get_event_loop()
            position = await loop.run_in_executor(None, self.client.get_open_position, symbol)

            if position:
                return {
                    'qty': int(position.qty),
                    'avg_entry_price': float(position.avg_entry_price),
                    'current_price': float(position.current_price),
                    'market_value': float(position.market_value),
                    'cost_basis': float(position.cost_basis),
                    'unrealized_pl': float(position.unrealized_pl),
                    'unrealized_plpc': float(position.unrealized_plpc),
                    'side': position.side
                }
            return None
        except Exception as e:
            logger.debug(f"Could not get position details for {symbol}: {e}")
            return None

    async def get_all_positions(self) -> List[Dict[str, Any]]:
        """
        Get ALL open positions from Alpaca.
        This is the source of truth for what positions we actually have.

        Returns:
            List of position dicts with symbol, qty, entry_price, current_price, pnl
        """
        try:
            loop = asyncio.get_event_loop()
            positions = await loop.run_in_executor(None, self.client.get_all_positions)

            result = []
            for pos in positions:
                result.append({
                    'symbol': pos.symbol,
                    'qty': int(pos.qty),
                    'avg_entry_price': float(pos.avg_entry_price),
                    'current_price': float(pos.current_price),
                    'market_value': float(pos.market_value),
                    'cost_basis': float(pos.cost_basis),
                    'unrealized_pl': float(pos.unrealized_pl),
                    'unrealized_plpc': float(pos.unrealized_plpc),
                    'side': pos.side
                })
            return result
        except Exception as e:
            logger.debug(f"Could not get all positions: {e}")
            return []

    async def close_position(self, symbol: str) -> Optional[Dict[str, Any]]:
        """
        Close position asynchronously using MARKET order (Alpaca default).
        WARNING: Market orders get destroyed by wide spreads on options.
        Use close_position_limit() for options instead.

        Returns:
            Dict with 'success', 'filled_avg_price', 'filled_qty' or None on error
        """
        try:
            loop = asyncio.get_event_loop()
            order = await loop.run_in_executor(None, self.client.close_position, symbol)

            # Extract fill information from the order
            filled_price = None
            filled_qty = None

            if order:
                order_id = order.id if hasattr(order, 'id') else None

                # Check if fill info is already available
                if hasattr(order, 'filled_avg_price') and order.filled_avg_price:
                    filled_price = float(order.filled_avg_price)
                if hasattr(order, 'filled_qty') and order.filled_qty:
                    filled_qty = float(order.filled_qty)

                # If no fill price yet, poll for it (market orders fill quickly)
                if filled_price is None and order_id:
                    for _ in range(5):  # Try up to 5 times over ~1 second
                        await asyncio.sleep(0.2)
                        try:
                            updated_order = await loop.run_in_executor(
                                None, self.client.get_order_by_id, order_id
                            )
                            if updated_order and hasattr(updated_order, 'filled_avg_price') and updated_order.filled_avg_price:
                                filled_price = float(updated_order.filled_avg_price)
                                if hasattr(updated_order, 'filled_qty') and updated_order.filled_qty:
                                    filled_qty = float(updated_order.filled_qty)
                                break
                        except Exception as poll_err:
                            logger.debug(f"Polling order {order_id}: {poll_err}")

                logger.info(f"Closed position for {symbol} @ ${filled_price:.4f}" if filled_price else f"Closed position for {symbol}")

            return {
                'success': True,
                'filled_avg_price': filled_price,
                'filled_qty': filled_qty,
                'order': order
            }
        except Exception as e:
            logger.error(f"Failed to close position for {symbol}: {e}")
            return {'success': False, 'error': str(e)}

    async def close_position_limit(
        self,
        symbol: str,
        qty: int,
        limit_price: float,
        timeout_seconds: float = 5.0,
        max_attempts: int = 3,
        price_relaxation: float = 0.25
    ) -> Optional[Dict[str, Any]]:
        """
        Close position using LIMIT order with adaptive pricing.
        Professional-grade exit execution for options.

        Args:
            symbol: Contract symbol
            qty: Number of contracts to sell
            limit_price: Initial limit price (should be near bid)
            timeout_seconds: Wait time for fill before retrying
            max_attempts: Max retries with relaxed pricing
            price_relaxation: How much to relax price each retry (as fraction toward bid)

        Returns:
            Dict with 'success', 'filled_avg_price', 'filled_qty'
        """
        loop = asyncio.get_event_loop()
        original_limit = limit_price

        for attempt in range(max_attempts):
            try:
                # Relax price on each retry (move toward bid for sells)
                if attempt > 0:
                    # For SELL, we relax DOWNWARD toward bid
                    limit_price = original_limit * (1 - attempt * price_relaxation * 0.1)
                    limit_price = round(limit_price, 2)
                    logger.info(f"Exit retry {attempt+1}/{max_attempts}: limit=${limit_price:.2f}")

                req = LimitOrderRequest(
                    symbol=symbol,
                    qty=qty,
                    side=OrderSide.SELL,
                    time_in_force=TimeInForce.DAY,
                    limit_price=limit_price
                )

                order = await loop.run_in_executor(None, self.client.submit_order, req)

                if order:
                    # Wait for fill
                    await asyncio.sleep(timeout_seconds)

                    # Check fill status
                    try:
                        order_status = await loop.run_in_executor(
                            None, self.client.get_order_by_id, str(order.id)
                        )

                        if order_status.filled_qty and int(order_status.filled_qty) > 0:
                            filled_price = float(order_status.filled_avg_price) if order_status.filled_avg_price else limit_price
                            logger.info(f"LIMIT EXIT FILLED: {symbol} @ ${filled_price:.2f} (limit was ${limit_price:.2f})")
                            return {
                                'success': True,
                                'filled_avg_price': filled_price,
                                'filled_qty': float(order_status.filled_qty),
                                'order': order_status
                            }
                        elif attempt < max_attempts - 1:
                            # Cancel and retry
                            try:
                                await loop.run_in_executor(
                                    None, self.client.cancel_order_by_id, str(order.id)
                                )
                                logger.info(f"Canceled unfilled exit order, retrying...")
                            except:
                                pass
                    except Exception as e:
                        logger.debug(f"Order status check failed: {e}")
                        # Assume might have filled
                        break

            except Exception as e:
                logger.error(f"Limit exit attempt {attempt+1} failed: {e}")

        # Fallback: Use market order if limit orders all failed
        logger.warning(f"Limit exits failed, falling back to MARKET for {symbol}")
        return await self.close_position(symbol)

    async def get_account(self) -> Optional[Dict[str, Any]]:
        """Get account info asynchronously"""
        try:
            loop = asyncio.get_event_loop()
            account = await loop.run_in_executor(None, self.client.get_account)
            return {
                'equity': float(account.equity),
                'cash': float(account.cash),
                'buying_power': float(account.buying_power),
                'portfolio_value': float(account.portfolio_value),
                'last_equity': float(account.last_equity),  # Previous day's equity
                'daily_pnl': float(account.equity) - float(account.last_equity),
                'daily_pnl_pct': ((float(account.equity) - float(account.last_equity)) / float(account.last_equity) * 100) if float(account.last_equity) > 0 else 0.0
            }
        except Exception as e:
            logger.error(f"Failed to get account: {e}")
            return None
