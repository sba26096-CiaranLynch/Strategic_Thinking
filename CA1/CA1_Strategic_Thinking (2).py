#!/usr/bin/env python
# coding: utf-8

# ### Predicting Football Match Outcomes Across Europe's Top Leagues Using Machine Learning Classification Models

# #### Add python libraries to analysis

# In[635]:


import pandas as pd
import seaborn as sns
get_ipython().run_line_magic('matplotlib', 'inline')
import matplotlib.pyplot as plt
import numpy as np


# #### Create a Function
# The function will run the following:  
# 
# 1. Reading the 6 csv files  
# 2. Rename columns.  
# 3. Create duplicate dataframe with required columns only.  
# 4. Create new columns for half time and full time goals.  
# 5. Create a Dictionary to replace League names from the csv files. 
# 6. Convert Date column from str to datetime()
# 7. Add a Season Column
# 
# source = https://www.geeksforgeeks.org/pandas/change-string-to-date-in-pandas-dataframe/
#     
# The purpose of this is to stop code duplication  

# In[640]:


def prepare_league(file_name): # file_name is a parameter given to the function

    # read in csv
    df = pd.read_csv(file_name)

    # rename columns
    df = df.rename(columns={
    "Div": "League",
    "HomeTeam": "Home_Team",
    "AwayTeam": "Away_Team",
    "FTHG": "FT_Home_Goals",
    "FTAG": "FT_Away_Goals",
    "FTR": "Result",
    "HTHG": "HT_Home_Goals",
    "HTAG": "HT_Away_Goals",
    "HST": "Home_Shots_On_Target",
    "AST": "Away_Shots_On_Target",
    "HC": "Home_Corners",
    "AC": "Away_Corners",
    } 
    )

    # create duplicate dataframe with required columns only
    df = df[
        ["Date", 
         "League", 
          "Home_Team", 
          "Away_Team", 
          "HT_Home_Goals",
          "HT_Away_Goals", 
          "FT_Home_Goals", 
          "FT_Away_Goals", 
          "Home_Shots_On_Target",
          "Away_Shots_On_Target",
          "Home_Corners",
          "Away_Corners",
          "Result"] 
    ].copy()

    # create new columns for half time and full time goals
    df["HT_Goals"] = (
    df["HT_Home_Goals"] + df["HT_Away_Goals"] 
    )

    df["FT_Goals"] = (
    df["FT_Home_Goals"] + df["FT_Away_Goals"] 
    )

    # create new columns for Total Shots on Target
    df["Total_Shots_On_Target"] = (
    df["Home_Shots_On_Target"] + df["Away_Shots_On_Target"] 
    )

     # create new columns for Goal Difference 
    df["Goal_Diff"] = (
    df["FT_Home_Goals"] - df["FT_Away_Goals"] 
    )

    # df["Away_Goal_Diff"] = (
    # df["FT_Away_Goals"] - df["FT_Home_Goals"] 
    # )



    # Create a Dictionary to replace League names from the csv files.  This will make it more readable once i created a merged dataframe
    df["League"] = df["League"].replace( 
        {
            "D1": "German Bundesliga",
            "E0": "English Premier League",
            "E1": "English Championship",
            "SP1": "Spanish La Liga",
            "I1": "Italian Serie A",
            "F1": "French Ligue 1",
        }
    )

    # Create a Dictionary to replace the result outcome
    df["Result"] = df["Result"].replace( 
        {
            "H": "Home Win",
            "A": "Away Win",
            "D": "Draw",
        }

    )

    # Convert date column to datetime format
    df["Date"] = pd.to_datetime(df["Date"], dayfirst=True)

    # Add a Season Column, using a lambda function, for example 2014/2015 will show as 2015 season
    # seasons run from August to May the following year
    #  8= August, so 8 to 12, i will add 1 to the year, so aug 2014 will show as 2015
    df["Season"] = df["Date"].apply(
        lambda x: x.year +1 if x.month >=8 else x.year
    )

    # reorder Columns
    df = df[
        ["Season",
         "Date",
         "League", 
         "Home_Team", 
         "Away_Team", 
         "HT_Home_Goals",
         "HT_Away_Goals", 
         "HT_Goals", # feature
         "FT_Home_Goals", 
         "FT_Away_Goals", 
         "FT_Goals", # feature
         "Home_Shots_On_Target",
         "Away_Shots_On_Target",
         "Total_Shots_On_Target", # feature
         "Home_Corners",
         "Away_Corners",
         # "Home_Goal_Diff", # feature
         "Goal_Diff", # feature
         "Result"] 
    ]



    return df




# #### Data Preparation For Bundesliga File

# 1.  CSV = Load the Bundesliga Master File  
# 
# Call the prepare_league function 

# In[641]:


df_Bundesliga = prepare_league("Bundesliga_Master.csv") 


# In[642]:


df_Bundesliga.head(5)


# In[643]:


df_Bundesliga.shape


# Check the date formats worked correctly

# In[644]:


df_Bundesliga["Date"].dtype


# In[645]:


print(df_Bundesliga["Date"].dt.day.head())
print(df_Bundesliga["Date"].dt.month.head())
print(df_Bundesliga["Date"].dt.year.head())


# In[646]:


df_Bundesliga.info()


# In[647]:


df_Bundesliga.isnull().sum()


# Find the isnull values listed above

# In[648]:


df_Bundesliga[df_Bundesliga['HT_Home_Goals'].isna()]


# Three missing values relating to half time statistics were identified for the Bundesliga fixture Union Berlin vs Bochum (14 December 2024)
# The match was abandoned due to spectator interruptions and Bochum was awarded the game 0-2
# Given the small number of observationa and not to distort the data, I believe that it is appropriate to delete this record

# In[649]:


df_Bundesliga = df_Bundesliga.dropna()


# Check Home_Team and Away_Team columns in case of duplicate naming.  
#     
# For example  FC Koln being also listed as FC Cologne

# In[650]:


sorted(df_Bundesliga["Home_Team"].unique() )


# In[651]:


sorted(df_Bundesliga["Away_Team"].unique() )


# No issues discovered with Team names in Bundesliga

# ******

# 2.  CSV = Load the Premier League Master File  
# 
# Call the prepare_league function 

# In[652]:


df_Premier = prepare_league("Premier_League_Master.csv") 


# In[653]:


df_Premier.head(5)


# In[654]:


df_Premier.info()


# In[655]:


df_Premier.shape


# In[656]:


df_Premier.isnull().sum()


# Check Home_Team and Away_Team columns in case of duplicate naming.   
# 
# For example  Nottm Forest being also listed as Nottingham Forest

# In[657]:


sorted(df_Premier["Home_Team"].unique() )


# In[658]:


sorted(df_Premier["Away_Team"].unique() )


# No issues discovered with Team names in Premier League

# ****

# 3. CSV = Load the English Championship Master File  
# 
# Call the prepare_league function

# In[659]:


df_Championship = prepare_league("Championship_Master.csv") 


# In[660]:


df_Championship.head(5)


# In[661]:


df_Championship.info()


# In[662]:


df_Championship.shape


# In[663]:


df_Championship.isnull().sum()


# Find the isnull values listed above

# In[664]:


df_Championship[df_Championship['HT_Home_Goals'].isna()]


# Above game was cancelled and Brentford were awarded the game 0-1. 
#     
# Based on the small number of observations and so as not to distort the data, I believe that it is appropriate to remove this fixture

# In[665]:


df_Championship = df_Championship.dropna()


# Check Home_Team and Away_Team columns in case of duplicate naming.  
# 
# For example Nottm Forest being also listed as Nottingham Forest

# In[666]:


sorted(df_Championship["Home_Team"].unique() )


# In[667]:


sorted(df_Championship["Away_Team"].unique() )


# No issues discovered with Team names in the English Championship
# 
# NB: some teams listed in the English Championship may also appear in the English Premier League, due to promotion and relegation between the leagues

# ****

# 4. CSV = Load the Spanish La Liga Master File  
# 
# Call the prepare_league function 

# In[668]:


df_LaLiga = prepare_league("La_Liga_Master.csv") 


# In[669]:


df_LaLiga.head(5)


# In[670]:


df_LaLiga.shape


# In[671]:


df_LaLiga.info()


# In[672]:


df_LaLiga.isnull().sum()


# Check Home_Team and Away_Team columns in case of duplicate naming.
#     
# For example  Ath MAdrid being also listed as Atletico Madrid

# In[673]:


sorted(df_LaLiga["Home_Team"].unique() )


# In[674]:


sorted(df_LaLiga["Away_Team"].unique() )


# No issues discovered with Team names in the Spanish La Liga

# *****

# 5. CSV = Load the Italian Serie A Master File  
# 
# Call the prepare_league function 

# In[675]:


df_SerieA = prepare_league("Serie_A_Master.csv") 


# In[676]:


df_SerieA.head(5)


# In[677]:


df_SerieA.info()


# In[678]:


df_SerieA.shape


# In[679]:


df_SerieA.isnull().sum()


# Find the isnull values listed above

# In[680]:


df_SerieA[df_SerieA['HT_Home_Goals'].isna()]


# The above Italian Serie A game was Sassuolo 2-1 Pescara but recorded as 0-3.  
# Given the small number of observations, I believe it s appropriate to drop this game form the statistics, so as not to distort data

# In[681]:


df_SerieA = df_SerieA.dropna()


# Check Home_Team and Away_Team columns in case of duplicate naming. 
#     
# For example Inter also listed as Inter Milan

# In[682]:


sorted(df_SerieA["Home_Team"].unique() )


# In[683]:


sorted(df_SerieA["Home_Team"].unique() )


# No issues discovered with Team names in the Italian Serie A

# ****

# 6. CSV = Load the French Ligue 1 Master File
# 
# Call the prepare_league function 

# In[684]:


df_Ligue1 = prepare_league("Ligue_1_Master.csv") 


# In[685]:


df_Ligue1.head(5)


# In[686]:


df_Ligue1.info()


# In[687]:


df_Ligue1.shape


# In[688]:


df_Ligue1.isnull().sum()


# Find the isnull values listed above

# In[689]:


df_Ligue1[df_Ligue1['HT_Home_Goals'].isna()]


# The above game was abandoned due to pitch invasion and was recorded as 0-0.  
#     
# Given the small number of observations and so not to dustort the data, I believe it is appropriate to drop this fixture

# In[690]:


df_Ligue1 = df_Ligue1.dropna()


# In[691]:


sorted(df_Ligue1["Home_Team"].unique() )


# In[692]:


sorted(df_Ligue1["Away_Team"].unique() )


# From investigation of French football teams, Ajaccio GFCO is also known as Gazelec FC Ajaccio.  
# Ajaccio is also known as AC Ajaccio.  They are 2 separate clubs and this is not a duplicate record.  
# 
# Paris Fc and Paris SG (Also known as PSG) are also 2 separate clubs, whose football stadioums are are also next door to each other.
# source   https://www.espn.co.uk/football/story/_/id/43909313/psg-paris-fc-joins-world-football-closest-stadium-rivalries
# 

# No issues discovered with Team names in the French Ligue 1

# ****

# ### Merge all dataFrames into 1 Master File
# 
# How to guide was used following the pandas documentation
# 
# Source =   https://pandas.pydata.org/pandas-docs/stable/user_guide/merging.html
# 
# 2nd Source = Join, Merge, Concat example on Moodle class Strategic Thinking 16 November 2026 (Accessed 16 November 2026)

# In[693]:


frames = [df_Bundesliga, df_Premier, df_Championship, df_LaLiga, df_SerieA, df_Ligue1]


# In[694]:


df_Master = pd.concat(frames)


# In[695]:


df_Master.head(5)


# In[696]:


df_Master.shape


# In[697]:


df_Master.isnull().sum()


# In[698]:


sorted(df_Master["Home_Team"].unique() )


# In[699]:


sorted(df_Master["Away_Team"].unique() )


# Check for duplicate rows

# In[700]:


duplicateRows = df_Master[df_Master.duplicated()]
print("The number of duplicate rows = ", len(duplicateRows))


# In[701]:


df_Master.info()


# Data from all 6 leagues is now merged into 1 Master file
# No duplicate Team names or duplicate rows exist
# All missing values or abandoned games have been dropped

# some of the numeric fields are listed as float or object.  I will change these to intger

# In[702]:


# create a list of columns that require transformation to integer
columns_convert = [
    "HT_Home_Goals",
    "HT_Away_Goals",
    "HT_Goals",
    "Home_Shots_On_Target",
    "Away_Shots_On_Target",
    "Total_Shots_On_Target",
    "Home_Corners",
    "Away_Corners"
]


df_Master[columns_convert] = df_Master[columns_convert].apply(pd.to_numeric, errors="coerce").astype("Int64")


# In[703]:


df_Master.info()


# ### Exploratory Data Analysis

# #### Descriptive Statistics

# In[704]:


df_Master.describe()


# ### Outlier Analysis
# 
# Create a new data frame for analysis called df_leagues
# 

# In[705]:


df_leagues = df_Master.copy()


# Analysis of Full Time Goals

# In[706]:


df_leagues["FT_Goals"].describe()


# In[707]:


sns.countplot(
    data=df_leagues,
    x="FT_Goals"
)

plt.title("Distribution of Total Goals")
plt.xlabel("Full Time Goals")
plt.ylabel("Frequency")


# Show Full Time Goals on a Distribution chart, by League

# In[708]:


sns.histplot(
    data = df_leagues,
    x = "FT_Goals", 
    bins = 20,
    hue = "League",
    kde = True,
    color = "Steelblue"
)

plt.title("Distribution of Total Goals before outliers have been removed")
plt.xlabel("Full Time Goals")
plt.ylabel("Frequency")
plt.show()


# Check Normality (using Shapiro_Wilk_test)

# In[709]:


from scipy import stats 
from scipy.stats import norm # for normality test 


# In[710]:


stat, p_value = stats.shapiro(df_leagues["FT_Goals"])

print(stat,p_value)


# In[711]:


if p_value >= 0.05:
    print("Sample appears to be normally distributed.")
else:
    print("Sample does not appear to be normally distributed.")


# Remove Outliers using IQR Method

# In[712]:


Before_Removal = len(df_leagues["FT_Goals"])
print(Before_Removal)


# In[713]:


Q1 = df_leagues["FT_Goals"].quantile(0.25)
Q3 = df_leagues["FT_Goals"].quantile(0.75)
IQR = Q3 - Q1
print("Q1= " , Q1)
print("Q3= " , Q3)
print("IQR= " , IQR)


# In[714]:


lower_bound2 = Q1 - (1.5 * IQR)
upper_bound2 = Q3 + (1.5 * IQR)

print("lower_bound =  " , lower_bound2)
print("upper_bound =  " , upper_bound2)


# In[715]:


df_leagues = df_leagues[
    (df_leagues["FT_Goals"] >= lower_bound2) &
     (df_leagues["FT_Goals"] <= upper_bound2)
      ]


# In[716]:


After_Removal = len(df_leagues["FT_Goals"])
print(After_Removal)


# Create a Boxplot showing results after outlier removal

# In[717]:


plt.figure(figsize=(10,6) )

sns.boxplot(
    data = df_leagues,
    x= df_leagues["FT_Goals"],
    y = df_leagues["League"], 
    hue = "League"
)


plt.title("Boxplot" )

plt.xlabel("Full Time Goals ")

plt.show()


# Show Distribution chart after Outliers have been removed

# In[718]:


sns.histplot(
    data = df_leagues,
    x = "FT_Goals", 
    bins = 20,
    hue = "League",
    kde = True,
    color = "Steelblue"
)

plt.title("Distribution of Total Goals after outliers have been removed, shown by league")
plt.xlabel("Full Time Goals")
plt.ylabel("Frequency")
plt.show()


# In[719]:


sns.histplot(
    data = df_leagues,
    x = "FT_Goals", 
    bins = 20,
    kde = True,
    color = "Steelblue"
)

plt.title("Distribution of Total Goals after outliers have been removed, shown by total")
plt.xlabel("Full Time Goals")
plt.ylabel("Frequency")
plt.show()


# In[ ]:





# Probability

# In[720]:


df_leagues.info()


# In[721]:


German_League = len(df_leagues[df_leagues["League"] == "German Bundesliga"]) / len(df_leagues)
print(f"Probability that a match was played in the  German Bundesliga : {German_League:.2%}")


# Joint Probability that a match was played in the German Bundesliga and had greater than 2.5 goals

# In[722]:


joint_prob = len(
            df_leagues[
             (df_leagues["League"] == "German Bundesliga") &
             (df_leagues["FT_Goals"] > 2.5)
             ] 
            )

print(joint_prob)


# In[723]:


PAB = joint_prob / len(df_leagues) 

print(f"The Probability that a match was played in the German Bundesliga and had over 2.5 goals is : {PAB:.2%}")


# ### Conditional Probability
# 
# Work out the Conditional Probability that the match was played in the German Bundesliga given it had over 2.5 goals

# In[724]:


over_two = len(df_leagues[df_leagues["FT_Goals"] > 2.5]) / len(df_leagues)
print(f"Probability of over 2.5 goals : {over_two:.2%}")


# In[725]:


PAB_Given_B = PAB / over_two
print(f"The Conditional Probability that P(A/B) is : {PAB_Given_B:.2%}")


# ### Bayes Theorem
# 
# Bayes Theorem is used to verify the conditional probability that a match was played in the German Bundesliga, given that the match had over 2.5 goals.  
#     
# P(A) = Probability that a match was played in the German Bundesliga
# 
# P(B) = Probability that a match had over 2.5 goals
# 
# P(B/A) = Probability that a match was played in the German Bundesliga, given that a match had over 2.5 goals

# In[726]:


PAB_Given_A = PAB / German_League
Bayes = (PAB_Given_A * German_League) / over_two
print(f"The Bayes theorem result is : {Bayes:.2%}")


# Probability analysis was conducted to examine the likelihood of matches occurring within the German Bundesliga and the occurrence of over 2.5 Goals.  
# 
# Joint and Conditional probabilities were calculated to check the relationships.  
# 
# Bayes' Theorem was subsequebtly applied to verify the conditional probability calculation.        

# ### Chi-Square Analysis
# 
# This analysis uses Chi-Square test of whether match outcome is independent of league, or does distribution of match outcomes vary across leagues. 
# 
# A 0.05 significance level is used.

# The Question:  Is the Match Outcome related to League
# 
# H₀: Match Outcome and League are independent (no association).  
#     
# H₁: Match Outcome and Leaguel are associated.

# In[735]:


import scipy.stats as stats
from scipy.stats import chi2_contingency
from scipy.stats import ttest_ind
from scipy.stats import f_oneway
from statsmodels.formula.api import ols
import statsmodels.api as sm
from scipy.stats import levene


# In[736]:


df_leagues[["League", "Result"]].head()


# source = https://www.geeksforgeeks.org/pandas/reshape-a-pandas-dataframe-using-stackunstack-and-melt-method/

# In[737]:


summary_table = (
    df_leagues
    .groupby(["League", "Result"])
    .size() # count rows in each group
    .unstack(fill_value=0) # pivot the results into columns
)

summary_table


# In[738]:


chi2, p_value, dof, expected = stats.chi2_contingency(summary_table)


# In[739]:


chi2, p_value, dof, expected


# In[740]:


print("Chi-square: ", chi2)
print("P-Value: ", p_value)


# The Chi-Square Test of Independence indicated a statistically significant association between football league and match outcome.  
# 
# The result produced a Chi-Square statistic of 31.25 and a p-value of 0.0005.  Since the p-value was less than the significance level of 0.05, the null hypothesis was rejected.. This suggests that the distribution of home wins, away wins and draws differ across the European Leagues.
# 
#     

# ###  ANOVA Test
# 
# - **H0:**: Null Hypotheses: Average Goals scored is equal across leagues
# - **H1:**: Alternative Hypotheses: At least one league has a different average goals scored

# In[741]:


bundes = df_leagues[
    df_leagues["League"] == "German Bundesliga"
    ]["FT_Goals"]

eng_champ = df_leagues[
    df_leagues["League"] == "English Championship"
    ]["FT_Goals"]

eng_prem = df_leagues[
    df_leagues["League"] == "English Premier League"
    ]["FT_Goals"]

la_liga = df_leagues[
    df_leagues["League"] == "Spanish La Liga"
    ]["FT_Goals"]

serie_A = df_leagues[
    df_leagues["League"] == "Italian Serie A"
    ]["FT_Goals"]

ligue = df_leagues[
    df_leagues["League"] == "French Ligue 1"
    ]["FT_Goals"]


# #### Test of equal variances (Levene)
# - **H0:** the variances of the groups are equal
# - **H1:** at least one variance is different

# In[742]:


# apply levene test to check if the variance is similar between groups

stat, p_value_lev = stats.levene(bundes, 
                                 eng_champ, 
                                 eng_prem,
                                 la_liga,
                                 serie_A,
                                 ligue)

# print(p_value_lev)
# print(stat)
print(f"The p-value is : {p_value_lev}")
print(f"The stat value is : {stat}")


# In[743]:


if (p_value_lev > 0.05):

     print ("The variance between groups are equal")

else:

     print ("The variance between groups are significantly different")


# The Levene Test for equality of variance produced a statistic of 5.99 and a p-value of less than 0.001.
# 
# Therefore, the null hypothesis of equal variance was rejected, suggesting that the variance in goals scored is not equal across the six different leagues.    

# #### Testing ANOVA after Levene test
# 
# A one-way ANOVA test was conducted to determine whether Average Goals scored is equal across leagues 
# The F-statistic compares the variation between groups divided by variation within groups.

# In[744]:


f_stat, p_value = f_oneway(
                            bundes, 
                            eng_champ, 
                            eng_prem,
                            la_liga,
                            serie_A,
                            ligue)


print(f"The F Stat is :  {f_stat} ")
print(f"The P Value is :  {p_value} ")


# In[745]:


model = ols("FT_Goals ~ C(League)", 
            data = df_leagues).fit()

anova_table = sm.stats.anova_lm(model, typ=1)

print(anova_table)


# In[748]:


# Show average Goals scored by League
avg_league = (
    df_leagues.groupby("League")["FT_Goals"].mean().sort_values(ascending = False)
)
print(avg_league)


# In[757]:


avg_league.plot(
    kind = "bar",
    color = "royalblue",
    edgecolor = "Black"
)

plt.title("Average Goals Scored Per Match by League")
plt.xlabel("League")
plt.ylabel("Average Goals")
plt.xticks(rotation = 80)
plt.tight_layout()

plt.show()


# Although the levene indicated unequal variances between the football leagues (p < 0.001), a one-way ANOVA test was still conducted due to the large sample size and relatively balanced group sizes.  
# 
# The ANOVA produced a F Statistic of 47.82 and a p-value of (1.95 * e -49),  which is substantially below than the 0.05 significance level.  Therefore, the null hypothesis was rejected, providing strong evidence that average number of goals per match are not equal across the different leagues. 
# 
# The ANOVA table indicated that League membership may have some variation in goals scored, but most variation occurs within leagues rather between Leagues. 
#     
# Many factors can influence goals scored, such as:
# 1. Team Quality
# 2. Home Advantage
# 3. Player availability
# 3. Tactics 
# 4. Other random events 
# 
# This conclusion is further supported by the The analysis of mean goals per league.  The German Bundesliga is the highest scoring league (2.98) and the English Championship the lowest (2.51).  These findings suggest that scoring patterns differ across European Football Leagues.

# ####  End of Data frame df_leagues

# ******

# Return to df_Master
# Show Boxplot of Goals scored by Match results

# Create a Boxplot to compare total shots on target with total goals

# In[437]:


sns.boxplot(
    data=df_league,
    x="FT_Goals",
    y="Total_Shots_On_Target"
)


# Create a  correlation matrix

# In[438]:


corr_matrix = df_Master.corr(numeric_only=True)
corr_matrix


# In[439]:


# create a seaborn heatmap
plt.figure(figsize=(8,6) )

sns.heatmap(
    corr_matrix,  
    annot=True,   
    cmap="coolwarm",  
    fmt=".2f" )      

plt.title("Correlation Matrix of  Variables")

plt.show()


# ****

# Show Analysis of Results
# 

# GroupBy Results

# In[440]:


df_Master.groupby("Result")[
        ["Home_Shots_On_Target",
         "Away_Shots_On_Target",
         "HT_Home_Goals",
         "HT_Away_Goals"]
    ].mean()


# In[441]:


round(df_Master["Result"].value_counts(normalize=True) * 100,2)


# In[442]:


result_pct = round(
    df_Master["Result"].value_counts(normalize=True) * 100,2)

result_pct.plot(
    kind = "bar",
    color = ["green",
             "grey",
             "red"
            ]
)

plt.title("Distribution of Match Outcomes")
plt.ylabel("Percentage")
plt.show()


# In[ ]:





# In[443]:


sns.boxplot(
    data = df_Master,
    x = "Result",
    y = "FT_Goals"
)

plt.title("Goals scored by Match Result")
plt.show()


# In[ ]:





# In[ ]:





# Show the top 10 teams of each League with the most wins in total (home and away wins)

# Premier League

# In[444]:


(

    pd.concat( [
        df_Master.loc[
            (df_Master["League"] == "English Premier League") &
            (df_Master["Result"] == "Home Win"), "Home_Team"
            ],
        df_Master.loc[
            (df_Master["League"] == "English Premier League") &
            (df_Master["Result"] == "Away Win"), "Away_Team"
            ]

        ]).value_counts().head(10)


)


# German Bundesliga

# In[445]:


(

    pd.concat( [
        df_Master.loc[
            (df_Master["League"] == "German Bundesliga") &
            (df_Master["Result"] == "Home Win"), "Home_Team"
            ],
        df_Master.loc[
            (df_Master["League"] == "German Bundesliga") &
            (df_Master["Result"] == "Away Win"), "Away_Team"
            ]

        ]).value_counts().head(10)


)


# Spanish La Liga

# In[446]:


(

    pd.concat( [
        df_Master.loc[
            (df_Master["League"] == "Spanish La Liga") &
            (df_Master["Result"] == "Home Win"), "Home_Team"
            ],
        df_Master.loc[
            (df_Master["League"] == "Spanish La Liga") &
            (df_Master["Result"] == "Away Win"), "Away_Team"
            ]

        ]).value_counts().head(10)


)


# Italian Serie A

# In[447]:


(

    pd.concat( [
        df_Master.loc[
            (df_Master["League"] == "Italian Serie A") &
            (df_Master["Result"] == "Home Win"), "Home_Team"
            ],
        df_Master.loc[
            (df_Master["League"] == "Italian Serie A") &
            (df_Master["Result"] == "Away Win"), "Away_Team"
            ]

        ]).value_counts().head(10)


)


# English Championship

# In[448]:


(

    pd.concat( [
        df_Master.loc[
            (df_Master["League"] == "English Championship") &
            (df_Master["Result"] == "Home Win"), "Home_Team"
            ],
        df_Master.loc[
            (df_Master["League"] == "English Championship") &
            (df_Master["Result"] == "Away Win"), "Away_Team"
            ]

        ]).value_counts().head(10)


)


# French Ligue 1

# In[449]:


(

    pd.concat( [
        df_Master.loc[
            (df_Master["League"] == "French Ligue 1") &
            (df_Master["Result"] == "Home Win"), "Home_Team"
            ],
        df_Master.loc[
            (df_Master["League"] == "French Ligue 1") &
            (df_Master["Result"] == "Away Win"), "Away_Team"
            ]

        ]).value_counts().head(10)


)


# In[ ]:





# In[ ]:





# In[ ]:





# In[ ]:




