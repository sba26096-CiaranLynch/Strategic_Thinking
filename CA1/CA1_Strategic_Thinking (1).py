#!/usr/bin/env python
# coding: utf-8

# ### Predicting Football Match Outcomes Across Europe's Top Leagues Using Machine Learning Classification Models

# #### Add python libraries to analysis

# In[1]:


import pandas as pd
import seaborn as sns
get_ipython().run_line_magic('matplotlib', 'inline')
import matplotlib.pyplot as plt
import numpy as np


# #### Create a Function
# The function will run the following:  
# 
# Reading the 6 csv files  
# 
# Rename columns.  
# 
# Create duplicate dataframe with required columns only.  
# 
# Create new columns for half time and full time goals.  
# 
# Create a Dictionary to replace League names from the csv files.    
#     
# The purpose of this is to stop code duplication  

# In[2]:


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


    return df




# #### Data Preparation For Bundesliga File

# 1.  CSV = Load the Bundesliga Master File  
# 
# Call the prepare_league function 

# In[3]:


df_Bundesliga = prepare_league("Bundesliga_Master.csv") 


# In[4]:


df_Bundesliga.head(5)


# In[5]:


df_Bundesliga.tail(5)


# In[6]:


df_Bundesliga.shape


# In[7]:


df_Bundesliga.info()


# In[8]:


df_Bundesliga.isnull().sum()


# Find the isnull values listed above

# In[9]:


df_Bundesliga[df_Bundesliga['HT_Home_Goals'].isna()]


# Three missing values relating to half time statistics were identified for the Bundesliga fixture Union Berlin vs Bochum (14 December 2024)
# The match was abandoned due to spectator interruptions and Bochum was awarded the game 0-2
# Given the small number of observationa and not to distort the data, I believe that it is appropriate to delete this record

# In[10]:


df_Bundesliga = df_Bundesliga.dropna()


# In[11]:


df_Bundesliga.isnull().sum()


# In[12]:


df_Bundesliga.tail(5)


# Check Home_Team and Away_Team columns in case of duplicate naming.  
#     
# For example  FC Koln being also listed as FC Cologne

# In[13]:


sorted(df_Bundesliga["Home_Team"].unique() )


# In[14]:


sorted(df_Bundesliga["Away_Team"].unique() )


# No issues discovered with Team names in Bundesliga

# ******

# 2.  CSV = Load the Premier League Master File  
# 
# Call the prepare_league function 

# In[15]:


df_Premier = prepare_league("Premier_League_Master.csv") 


# In[16]:


df_Premier.head(5)


# In[17]:


df_Premier.tail(5)


# In[18]:


df_Premier.info()


# In[19]:


df_Premier.shape


# In[20]:


df_Premier.isnull().sum()


# Check Home_Team and Away_Team columns in case of duplicate naming.   
# 
# For example  Nottm Forest being also listed as Nottingham Forest

# In[21]:


sorted(df_Premier["Home_Team"].unique() )


# In[22]:


sorted(df_Premier["Away_Team"].unique() )


# No issues discovered with Team names in Premier League

# ****

# 3. CSV = Load the English Championship Master File  
# 
# Call the prepare_league function

# In[23]:


df_Championship = prepare_league("Championship_Master.csv") 


# In[24]:


df_Championship.head(5)


# In[25]:


df_Championship.tail(5)


# In[26]:


df_Championship.info()


# In[27]:


df_Championship.shape


# In[28]:


df_Championship.isnull().sum()


# Find the isnull values listed above

# In[29]:


df_Championship[df_Championship['HT_Home_Goals'].isna()]


# Above game was cancelled and Brentford were awarded the game 0-1. 
#     
# Based on the small number of observations and so as not to distort the data, I believe that it is appropriate to remove this fixture

# In[30]:


df_Championship = df_Championship.dropna()


# In[31]:


df_Championship.isnull().sum()


# Check Home_Team and Away_Team columns in case of duplicate naming.  
# 
# For example Nottm Forest being also listed as Nottingham Forest

# In[32]:


sorted(df_Championship["Home_Team"].unique() )


# In[33]:


sorted(df_Championship["Away_Team"].unique() )


# No issues discovered with Team names in the English Championship
# 
# NB: some teams listed in the English Championship may also appear in the English Premier League, due to promotion and relegation between the leagues

# ****

# 4. CSV = Load the Spanish La Liga Master File  
# 
# Call the prepare_league function 

# In[34]:


df_LaLiga = prepare_league("La_Liga_Master.csv") 


# In[35]:


df_LaLiga.head(5)


# In[36]:


df_LaLiga.tail(5)


# In[37]:


df_LaLiga.shape


# In[38]:


df_LaLiga.info()


# In[39]:


df_LaLiga.isnull().sum()


# Check Home_Team and Away_Team columns in case of duplicate naming.
#     
# For example  Ath MAdrid being also listed as Atletico Madrid

# In[40]:


sorted(df_LaLiga["Home_Team"].unique() )


# In[41]:


sorted(df_LaLiga["Away_Team"].unique() )


# No issues discovered with Team names in the Spanish La Liga

# *****

# 5. CSV = Load the Italian Serie A Master File  
# 
# Call the prepare_league function 

# In[42]:


df_SerieA = prepare_league("Serie_A_Master.csv") 


# In[43]:


df_SerieA.head(5)


# In[44]:


df_SerieA.tail(5)


# In[45]:


df_SerieA.info()


# In[46]:


df_SerieA.shape


# In[47]:


df_SerieA.isnull().sum()


# Find the isnull values listed above

# In[48]:


df_SerieA[df_SerieA['HT_Home_Goals'].isna()]


# The above Italian Serie A game was Sassuolo 2-1 Pescara but recorded as 0-3.  
# Given the small number of observations, I believe it s appropriate to drop this game form the statistics, so as not to distort data

# In[49]:


df_SerieA = df_SerieA.dropna()


# In[50]:


df_SerieA.isnull().sum()


# Check Home_Team and Away_Team columns in case of duplicate naming. 
#     
# For example Inter also listed as Inter Milan

# In[51]:


sorted(df_SerieA["Home_Team"].unique() )


# In[52]:


sorted(df_SerieA["Home_Team"].unique() )


# No issues discovered with Team names in the Italian Serie A

# ****

# 6. CSV = Load the French Ligue 1 Master File
# 
# Call the prepare_league function 

# In[53]:


df_Ligue1 = prepare_league("Ligue_1_Master.csv") 


# In[54]:


df_Ligue1.head(5)


# In[55]:


df_Ligue1.tail(5)


# In[56]:


df_Ligue1.info()


# In[57]:


df_Ligue1.shape


# In[58]:


df_Ligue1.isnull().sum()


# Find the isnull values listed above

# In[59]:


df_Ligue1[df_Ligue1['HT_Home_Goals'].isna()]


# The above game was abandoned due to pitch invasion and was recorded as 0-0.  
#     
# Given the small number of observations and so not to dustort the data, I believe it is appropriate to drop this fixture

# In[60]:


df_Ligue1 = df_Ligue1.dropna()


# In[61]:


df_Ligue1.isnull().sum()


# In[62]:


sorted(df_Ligue1["Home_Team"].unique() )


# In[63]:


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
# source  https://pandas.pydata.org/pandas-docs/stable/user_guide/merging.html

# In[64]:


frames = [df_Bundesliga, df_Premier, df_Championship, df_LaLiga, df_SerieA, df_Ligue1]


# In[65]:


df_Master = pd.concat(frames)


# In[66]:


df_Master.head(5)


# In[67]:


df_Master.tail(5)


# In[68]:


df_Master.shape


# In[69]:


df_Master.isnull().sum()


# In[70]:


sorted(df_Master["Home_Team"].unique() )


# In[71]:


sorted(df_Master["Away_Team"].unique() )


# Check for duplicate rows

# In[72]:


duplicateRows = df_Master[df_Master.duplicated()]
print("The number of duplicate rows = ", len(duplicateRows))


# In[73]:


df_Master.info()


# Data from all 6 leagues is now merged into 1 Master file
# No duplicate Team names or duplicate rows exist
# All missing values or abandoned games have been dropped

# some of the numeric fields are listed as float or object.  I will change these to intger

# In[74]:


# create a list of columns that require transformation to integer
columns_convert = [
    "HT_Home_Goals",
    "HT_Away_Goals",
    "HT_Goals",
    "Home_Shots_On_Target",
    "Away_Shots_On_Target",
    "FT_Home_Goals",
    "FT_Away_Goals",
    "Total_Shots_On_Target",
    "Home_Corners",
    "Away_Corners"

]


df_Master[columns_convert] = df_Master[columns_convert].apply(pd.to_numeric, errors="coerce").astype("Int64")


# In[75]:


df_Master.info()


# ### Exploratory Data Analysis

# #### Descriptive Statistics

# In[76]:


df_Master.describe()


# Analysis of Full Time Goals

# In[77]:


sns.countplot(
    data=df_Master,
    x="FT_Goals"
)

plt.title("Distribution of Total Goals")
plt.xlabel("Full Time Goals")
plt.ylabel("Frequency")


# Show Full Time Goals on a Distribution chart

# In[78]:


sns.histplot(
    data=df_Master,
    x="FT_Goals", 
    bins=12,
    kde=True,
    color="Steelblue"
)

plt.title("Distribution of Total Goals")
plt.xlabel("Full Time Goals")
plt.ylabel("Frequency")
plt.show()


# Check Normality (using Shapiro_Wilk_test)

# In[79]:


from scipy import stats 
from scipy.stats import norm # for normality test 


# In[80]:


stat, p_value = stats.shapiro(df_Master["FT_Goals"])

print(stat,p_value)


# In[81]:


if p_value >= 0.05:
    print("Sample appears to be normally distributed.")
else:
    print("Sample does not appear to be normally distributed.")


# In[ ]:





# Create a Boxplot to compare total shots on target with total goals

# In[82]:


sns.boxplot(
    data=df_Master,
    x="FT_Goals",
    y="Total_Shots_On_Target"
)


# In[83]:


df_Master.info()


# Create a  correlation matrix

# In[84]:


corr_matrix = df_Master.corr(numeric_only=True)
corr_matrix


# In[85]:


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

# In[86]:


df_Master.groupby("Result")[
        ["Home_Shots_On_Target",
         "Away_Shots_On_Target",
         "HT_Home_Goals",
         "HT_Away_Goals"]
    ].mean()


# In[87]:


sns.countplot(
    data=df_Master,
    x="Result"
)

plt.title("Chart of Results")
plt.xlabel("Result")
plt.ylabel("Frequency")


# In[88]:


round(df_Master["Result"].value_counts(normalize=True) * 100,2)


# Show the top 10 teams of each League with the most wins in total (home and away wins)

# Premier League

# In[89]:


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

# In[90]:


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

# In[91]:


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

# In[92]:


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

# In[93]:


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

# In[94]:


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




