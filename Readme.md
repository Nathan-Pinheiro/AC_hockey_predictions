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

This pargraph will foreach of us explain how we used AI to help us working on this project.

## Nathan : 

For this project, I was mainly working on the ranking preditions. About this task, AI was used all along the process in different ways, but in an implementation level whether than a thinking process.

I'm certain that using AI helped me having better results, by allowing me to focus about the decisions and having an high-level view of the situation whether than focusing on the implementation.

To be more detailed about this :

What I've done with AI :
- the mockups of the models I intended to use
- plots and all visualisations (that I refined afterward to better show what I want)

What I've done without AI :
- The decisions and the analysis of the situations (particularly the decision to do a walk forward, with a fixed k)
- The reorganising, explaining part (all .md cells I've done are written by me. I think this is really important to explain and understand in a better way what have been done).

My idea was to get in the end, a notebook, where you can just close all code cells, run them and read the .md cells and see the visualisations plotted, in order to fully understand and follow what was done.

## Susana : 

## Jules : 