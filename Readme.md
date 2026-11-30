# Task description

Ice hockey, known simply as hockey in North America and parts of Europe, is a team sport played on an ice rink in which two opposing teams use sticks to control and shoot a puck into the opponent's net. Each team fields six players on the ice at a time, including a goaltender. The team with the highest score after an hour of gameplay is declared the winner; ties are broken in overtime or a shootout. It is a full contact game and one of the more physically demanding team sports.

Ice hockey seasons in North America are divided into two main phases. First, teams compete in a regular season within their respective divisions and conferences to accumulate points and secure the highest possible standing. At the end of the regular season, a fixed number of top-performing teams qualify for the postseason playoffs, where they compete in elimination series to win the championship trophy.

Using the historical ice hockey data provided in this assignment, the goal is to develop machine learning models to predict the following for the target test season:

(a) The final regular season ranking of teams 
(b) The set of teams that will change coaches 
(c) How many penalty minutes (PIM) each player will accumulate during the regular season


For all project questions, you should assume that the day you are making the predictions is the day before the first game of a new season. The predictions are for that new season starting tomorrow.

# Setup

## Prerequisites
- [uv](https://docs.astral.sh/uv/getting-started/installation/) installed
- Python version defined in `.python-version` (uv will install it automatically if missing)

## Installation

```bash
# Clone the repository
git clone <repo-url>
cd <repo-name>
```

```bash
# Install dependencies and run the lab
uv sync
uv run --with jupyter jupyter lab
```

## Project structure :

This project is divided in 3 main folders, that aims to answer each one of the 3 questions

Each question is generaly split in 4 parts :

- data preparation      The data preparation for nexts folders
- analysis              A complete analysis of the question
- prediction            The training and evaluation of the model onto the dataset available
- validation            The predictions of the trained model on the validation dataset

## Notebooks :

penalty_minutes/    // Question C
- 1-
- 2-
- 3-

ranking/            // Question A
- 1-data_preparation
- 2-analysis
- 3-predictions
- 4-validations

coach/              // Question B
- 

# AI use :

// Insert AI use paragraph