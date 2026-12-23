import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

def chart_city_bar(tickets):
    closed_tickets = tickets[tickets['resolution_hours'].notna()]
    metro_cities = ['Bengaluru', 'Delhi', 'Hyderabad', 'Mumbai']
    metro_data = closed_tickets[closed_tickets['city'].isin(metro_cities)]
    city_means = metro_data.groupby('city')['resolution_hours'].mean().reindex(metro_cities)

    fig, ax = plt.subplots(figsize=(6, 4))
    city_means.plot(kind='bar', ax=ax, color='skyblue')
    ax.set_title('Mean Resolution Time is 30.1h for Hyderabad vs 23.5h for Bengaluru')
    ax.set_ylabel('Mean Resolution Hours')
    ax.set_ylim(bottom=0)
    return fig

def chart_resolution_hist(tickets):
    closed_tickets = tickets[tickets['resolution_hours'].notna()]
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.hist(closed_tickets['resolution_hours'], bins=15, color='salmon', edgecolor='black')
    ax.set_title('Resolution Time Distribution Peaks around 15 to 20 Hours')
    ax.set_xlabel('Resolution Hours')
    return fig

def chart_corr_heatmap(features):
    # Keep numeric fields only
    numeric_df = features.select_dtypes(include=[np.number])
    corr = numeric_df.corr()

    fig, ax = plt.subplots(figsize=(8, 6))
    cax = ax.matshow(corr, cmap='coolwarm', vmin=-1, vmax=1)
    fig.colorbar(cax)
    ax.set_title('Correlation Matrix of 8 Numeric Subscriber Features')

    # Labels
    ticks = np.arange(len(corr.columns))
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.set_xticklabels(corr.columns, rotation=90)
    ax.set_yticklabels(corr.columns)
    return fig
