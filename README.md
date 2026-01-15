# 🏀 NBA Process Mining Analysis

Application of **Process Mining** techniques to NBA game data to discover game flow patterns, player behavior, and performance analysis. Comparative analysis between **1998** and **2015** seasons.

## 📊 About the Project

This project applies process mining to event logs (play-by-play) from professional NBA basketball games. We use the **PM4Py** library to discover:

- **Directly-Follows Graphs (DFG)** - Game flow visualization
- **Behavior patterns** of specific players
- **Bottlenecks and interruptions** in game dynamics
- **Spatial distribution of shots** and conversion rates
- **Performance metrics** by player and team

### 🎯 Objectives

1. Transform play-by-play data into structured event logs
2. Discover game processes using process mining techniques
3. Analyze activity patterns and transitions between events
4. Identify bottlenecks that impact game flow
5. Compare strategies and performance across different eras (1998 vs 2015)


## 🔄 Analysis Pipeline

### 1️⃣ **Data Transformation** (`transform_events_log.ipynb`)

Converts raw play-by-play data into structured event logs in PM4Py format:

- **Case ID**: Unique game identifier
- **Activity**: Event type (Shot, Foul, Rebound, etc.)
- **Timestamp**: Moment of the event in the game
- **Player**: Player responsible for the event
- **Additional attributes**: Coordinates (x, y), distance, result, etc.

### 2️⃣ **General Process Analysis**

#### **General Statistics**
- Total events per season
- Number of games (cases)
- Activity distribution
- Average trace length (events per game)

#### **Process Discovery**
- **Directly-Follows Graph (DFG)**: Visualizes event flow
- **Transition Matrix**: Heatmap of sequential activities
- **Activity Frequency**: Top most common activities

### 3️⃣ **Bottleneck Analysis**

Identification of events that interrupt game flow:

- **Fouls**: Personal, Offensive, Shooting
- **Turnovers**: Ball possession loss
- **Timeouts**: Time requests
- **Violations**: Rule violations
- **Reviews**: Play reviews

**Metrics**:
- Frequency by bottleneck type
- Distribution by game period
- Percentage of interruption events

### 4️⃣ **Spatial Shot Analysis**

#### **Heat Maps (Shot Charts)**
- Geographic distribution of all shots
- Comparison: Made vs Missed shots
- Conversion rate by court region

#### **Shot Statistics**
- Field Goal Percentage (FG%)
- Distribution by type (2PT, 3PT, Free Throw)
- Average distance analysis

### 5️⃣ **Individual Player Analysis**

#### **1998 Season**
- **Michael Jordan** (Chicago Bulls)
- **Karl Malone** (Utah Jazz)
- **Scottie Pippen** (Chicago Bulls)
- **Reggie Miller** (Indiana Pacers)

#### **2015 Season**
- **Stephen Curry** (Golden State Warriors) - MVP 2014-15
- **LeBron James** (Cleveland Cavaliers)

**For each player**:
- Top 10 most frequent activities
- Process flow matrix (Transition heatmap)
- Shot chart with x, y coordinates
- Shooting efficiency statistics (FG%)

---

## 🛠️ Technologies Used

- **Python 3.x**
- **Pandas** - Data manipulation
- **PM4Py** - Process Mining (DFG, Log Conversion)
- **Matplotlib** - Basic visualizations
- **Seaborn** - Statistical visualizations
- **NumPy** - Numerical operations

---

## 🚀 How to Run

### 1. Clone the repository

```bash
git clone https://github.com/LucasAlves12/nba-process-mining.git
cd nba-process-mining
```

### 2. Install dependencies

```bash
pip install pandas pm4py matplotlib seaborn numpy
```

### 3. Run the analyses

**Option 1: Jupyter Notebook**
```bash
jupyter notebook analise.ipynb
```

**Option 2: Python Scripts**
```bash
python analise_1998.py
python analise_2015.py
```

---

## 📈 Key Results

### 🔍 Process Discovery

- **DFG (2015)**: Reveals transition patterns between activities
- **Top activities**: Rebound, Shot, Foul dominate the flow
- **Most frequent transitions**: Rebound → Shot, Shot → Rebound

### ⚠️ Identified Bottlenecks

- **~25-30%** of events are bottlenecks (interruptions)
- **Fouls** are the main bottleneck
- Bottlenecks increase in **final periods** (game pressure)

### 🏀 Shot Analysis

#### **Hot Zones**
- High conversion near the basket (<5 feet)
- Corner 3-pointers have good efficiency
- Mid-range has lower conversion rate

#### **Evolution 1998 → 2015**
- **Significant increase in 3-point shots**
- Stephen Curry revolutionizes the game with 3PT volume
- Lower concentration of mid-range shots in 2015

---

## 👥 Player Analysis

### Stephen Curry (2015) - MVP
- **FG%**: ~45%
- **Specialty**: Long-range shots (3PT)
- **Pattern**: High frequency of 3PT Shot Made

### LeBron James (2015)
- **FG%**: ~48%
- **Style**: Versatility (Drives, Post-Up, 3PT)
- **Pattern**: Balance between assists and shots

### Michael Jordan (1998)
- **FG%**: ~46%
- **Style**: Dominant mid-range
- **Pattern**: Jumpshots and drives to the basket

---

## 📊 Generated Visualizations

### General Analyses
- `top_activities.png` - Bar chart of most frequent activities
- `case_length_dist.png` - Distribution of events per game
- `process_heatmap.png` - Activity transition matrix
- `dfg_processo_completo.png` - Directly-Follows Graph (DFG)

### Shot Analyses
- `mapa_arremessos_completo.png` - Scatter plot + hexbin density
- `comparacao_convertidos_errados.png` - Made vs Missed shots
- `taxa_conversao_por_regiao.png` - FG% heatmap by zone

### Bottleneck Analyses
- `analise_gargalos.png` - Distribution of interruption types
- `gargalos_por_periodo.png` - Evolution throughout the game

### Individual Analyses
- `{player}_activities.png` - Player's top activities
- `{player}_heatmap.png` - Player's process flow
- `{player}_shotchart.png` - Shot map

---

## 📚 References

- **PM4Py Documentation**: [https://pm4py.fit.fraunhofer.de/](https://pm4py.fit.fraunhofer.de/)
- **Process Mining**: Van der Aalst, W. (2016). Process Mining: Data Science in Action
- **NBA Stats**: [NBA Play-by-Play Data (1997-2023)](https://www.kaggle.com/datasets/szymonjwiak/nba-play-by-play-data-1997-2023)

---

## 🤝 Contributing

Contributions are welcome! Feel free to:

1. Fork the project
2. Create a branch (`git checkout -b feature/new-analysis`)
3. Commit your changes (`git commit -m 'Add new analysis'`)
4. Push to the branch (`git push origin feature/new-analysis`)
5. Open a Pull Request

---

## 📝 License

This project is open source and available for educational purposes.

---

## 👤 Author

**Lucas Alves**

- GitHub: [@LucasAlves12](https://github.com/LucasAlves12)
- Project: Final Assignment - Data Mining (2025.2)

---

## 🎓 Academic Context

Project developed as a final assignment for the **Data Mining** course, applying Process Mining techniques to real sports data for process discovery, performance analysis, and behavioral pattern identification.
