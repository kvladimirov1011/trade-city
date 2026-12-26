# Trade City

Day trading bot that uses fake money on an Alpaca paper account.
It trades the first 5 minute candle of the day, long or short, and shows
the results as a 3D city. Not financial advice.

- `larpbot.py` is the bot
- `trade_city.html` is the city, download it and open it in a browser
- `.github/workflows/tradecity.yml` runs the bot on weekdays

The Alpaca keys are repo secrets called `TRADECITY_KEY` and `TRADECITY_SECRET`.
