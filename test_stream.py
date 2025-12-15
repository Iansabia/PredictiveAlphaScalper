#!/usr/bin/env python3
"""Test minimal Alpaca websocket connection"""
import os
import asyncio
from dotenv import load_dotenv
load_dotenv(override=True)

from alpaca.data.live.crypto import CryptoDataStream

async def main():
    print("Creating single CryptoDataStream...")
    stream = CryptoDataStream(
        os.getenv('ALPACA_API_KEY'),
        os.getenv('ALPACA_SECRET_KEY')
    )

    received = []
    async def on_quote(data):
        received.append(data)
        print(f"Got quote: {data.symbol} bid={data.bid_price} ask={data.ask_price}")
        if len(received) >= 5:
            print(f"\nSUCCESS! Connection works - got {len(received)} quotes")
            # Exit after confirming it works
            raise KeyboardInterrupt()

    stream.subscribe_quotes(on_quote, 'BTC/USD')

    print("Starting stream (waiting for quotes)...")
    try:
        await stream._run_forever()
    except KeyboardInterrupt:
        print("Test complete!")

if __name__ == "__main__":
    asyncio.run(main())
