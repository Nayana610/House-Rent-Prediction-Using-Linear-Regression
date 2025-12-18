import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error

df = pd.read_csv("house_rent.csv")
#print(df.head())
#print(df.shape)
#print(df.describe())

#preprocessing
#print(df.isnull())
df["age"].fillna(df["age"].mean(), inplace=True)
#print(df)

#print(df.isnull())
#print(df.duplicated())

#def i/p and o/p
x = df[["size_sqft","bedrooms","age"]]
y = df[["rent"]]

x_train, x_test, y_train, y_test = train_test_split(x,y,test_size=0.2,random_state=42)


#train
model = LinearRegression()
model.fit(x_train,y_train)

#pedict
y_pred = model.predict(x_test)
#print(y_pred)


mae = mean_absolute_error(y_test,y_pred)
print(mae)

#The size (sqft) and number of bedrooms are the most influential features for predicting rent, with larger houses and more bedrooms typically commanding higher rent.

#Yes, the model performance is acceptable.The predictions closely follow the actual rent values in the dataset.
