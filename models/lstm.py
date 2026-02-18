from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.optimizers import Adam

def build_lstm(
   input_shape,
   units=64,
   dropout=0.2,
   learning_rate=0.001
):
   """
   input_shape: (timesteps, features)
   """

   model = Sequential()

   model.add(
       LSTM(
           units=units,
           input_shape=input_shape
       )
   )

   model.add(Dropout(dropout))

   model.add(Dense(1))


   # Compile model
   model.compile(
       optimizer=Adam(learning_rate=learning_rate),
       loss="mse"
   )


   return model