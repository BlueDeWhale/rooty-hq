# Rooty HQ

A student prototype by Team Putra Learner. It plans tomorrow for each outlet of a fast-food chain: what to sell first, what to prepare and who to message.

> **Not an official A&W or Kabel project page.** It is not connected to any A&W system. Outlets, sales, stock and members are simulated. Brand names belong to their owners.

![Manager page: tomorrow's plan](images/tomorrow.png)

## What you can try

| Page | What it does |
|---|---|
| Customer kiosk | Shows two or three lunch sets that keep the minimum profit, then offers one side |
| Manager, Tomorrow | Forecasts orders by hour. Change the outlet, rain, payday week or Puasa |
| Manager, Pilot outlets | Compares five example outlets |
| Manager, Advanced | Change menu items, costs, prices and the minimum profit, and see the result |
| Member phone | Shows a message near the member's usual order time |

## How it works

- **Forecast:** a LightGBM model, trained in Python on about two years of simulated sales. The trained model runs in the browser.
- **Lunch sets:** a formula with our own scores for good pairs, food cost and time of day.
- **Notes, missions and answers:** example text filled with the numbers on the page. This version does not call any AI service and needs no API key.

## What is real and what is not

| Data | Type |
|---|---|
| Menu prices | Real, read on 18 Dec 2026. They may have changed |
| Food cost | Estimate: 46% of the menu price |
| Orders, stock, members, rain and Puasa effects | Simulated or assumed by us |

On eight hidden weeks of **simulated** sales, the forecast missed by about 7% a day. Copying last week missed by about 14%. This shows that the method works. It does not show A&W's real sales.

## Run it

Open `index.html` in a browser. There is nothing to install.

To train the forecast again:

```bash
cd forecast
pip install -r requirements.txt
python rooty_forecast.py
```

This writes a new `model.json`. The website already has its own copy of the model inside `index.html`.

## Notes

- Changes you make on the page are saved only in your own browser.
- The font comes from Google Fonts. Without internet, the page uses a normal font.
- Built with the help of AI tools.

## Team
- BlueDeWhale: data, demand forecast and prototype
- Jin: strategy, testing and A&W research
- Win: costs, profit model and number checks 
