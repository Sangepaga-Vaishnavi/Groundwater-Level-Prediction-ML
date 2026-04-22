from tkinter import messagebox
from tkinter import *
from tkinter import filedialog
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from keras.models import Sequential
from keras.layers import Dense
from keras.optimizers import Adam
from tensorflow.keras.utils import to_categorical

# --- GLOBAL VARIABLE DECLARATION AND INITIALIZATION ---
main = Tk() 
main.title("Ground Water Modeling")
# Set a standard size that looks good with the new layout
main.geometry("1280x750") 

# Initialize all global variables
global data, X, y, X_train, X_test, y_train, y_test, rfc_model, model
global r_acc, acc

data = None
X, y = None, None
X_train, X_test, y_train, y_test = None, None, None, None
rfc_model, model = None, None

r_acc = 0.0
acc = 0.0

# --- FUNCTION DEFINITIONS (No changes needed here, only GUI is updated) ---

def upload():
    global data
    try:
        # NOTE: Ensure 'Dataset/WaterLevel.csv' exists relative to your script
        data = pd.read_csv("Dataset/WaterLevel.csv") 
        text.delete('1.0', END)
        text.insert(END, "Dataset loaded successfully. ✅\n\n")
        text.insert(END, "Head of Data:\n")
        text.insert(END, data.head().to_string())
    except FileNotFoundError:
        messagebox.showerror("Error", "Dataset/WaterLevel.csv not found. Please check the file path.")

def preprocess():
    global X_train, X_test, y_train, y_test, data, X, y
    if data is None:
        messagebox.showerror("Error", "Please upload the dataset first.")
        return

    text.delete('1.0', END)
    
    text.insert(END, "--- DEBUG: Column Headers Read by Python ---\n")
    text.insert(END, str(data.columns.tolist()) + "\n\n")
    
    try:
        TARGET_COLUMN = 'Situation' 
        
        # 1. Data Cleaning and Mapping
        data[TARGET_COLUMN] = data[TARGET_COLUMN].astype(str).str.strip() 
        data[TARGET_COLUMN] = data[TARGET_COLUMN].map({'EXCESS':1, 'SEMICRITICAL':2, 'MODERATED':3, 'CRITICAL':4})
        
        if data[TARGET_COLUMN].isnull().any():
            messagebox.showwarning("Warning", "Data Mapping Failed! There are still non-numeric or unmapped string values in the target column.")
            return

        # 2. Extract Features (X) and Target (y)
        # X: Drop the 'Situation' column, and then skip the first column (likely 'States')
        X_df = data.drop(columns=[TARGET_COLUMN])
        X = X_df.iloc[:, 1:].values # Skip the first column ('States') and convert to numpy array
        
        # Y: Extract the target column
        y = data[TARGET_COLUMN].values 
        
        # 3. Shuffle Data
        indices = np.arange(X.shape[0])
        np.random.shuffle(indices)
        X = X[indices]
        y = y[indices]
        
        # 4. One-Hot Encoding for Target Variable (y)
        y = to_categorical(y, num_classes=5) 

        # 5. Split Data
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=2)
        
        text.insert(END, "Data Preprocessing Complete. Partitioning done. 📊\n")
        text.insert(END, "Total Dataset Records: " + str(len(data)) + "\n")
        text.insert(END, "80% Data Splitted As Training: " + str(len(X_train)) + "\n")
        text.insert(END, "20% Data Splitted As Testing: " + str(len(X_test)) + "\n")
        
    except KeyError as e:
        messagebox.showerror("Error", f"KeyError: Target column name is wrong. The code expected '{TARGET_COLUMN}' but got error: {e}. Check your CSV header for the exact name.")
    except IndexError:
        messagebox.showerror("Error", "IndexError: Column indexing failed. Your CSV file may have too few or too many columns. Check columns 1-11.")
    except ValueError:
         messagebox.showerror("Error", "ValueError: Data conversion failed. Ensure all feature columns (1-10) contain only numbers.")
    except Exception as e:
        messagebox.showerror("General Error", f"An unexpected error occurred during preprocessing: {e}")

def runRForest():
    global r_acc, rfc_model, X_train, y_train, X_test, y_test
    if X_train is None:
        messagebox.showerror("Error", "Please run 'Generate Train & Test Model' first.")
        return

    rfc_model = RandomForestClassifier(n_estimators=100, random_state=42)
    
    text.insert(END, "\nTraining Random Forest... 🌳\n")
    main.update()
    
    rfc_model.fit(X_train, y_train)
    
    pred_mdl = rfc_model.predict(X_test)
    
    y_test_flat = np.argmax(y_test, axis=1)
    pred_mdl_flat = np.argmax(pred_mdl, axis=1)

    racc = accuracy_score(y_test_flat, pred_mdl_flat)
    r_acc = racc * 100
    
    text.insert(END, "\nRandom Forest Algorithm Complete.\n")
    text.insert(END, f"Random Forest Test Accuracy: {r_acc:.2f}%\n")

def runDCNN():
    global model, acc, X_train, y_train, X_test, y_test
    if X_train is None:
        messagebox.showerror("Error", "Please run 'Generate Train & Test Model' first.")
        return

    model = Sequential()
    # Ensure input_shape matches the number of features (X_train.shape[1] is dynamic)
    model.add(Dense(100, input_shape=(X_train.shape[1],), activation='relu', name='fc1'))
    model.add(Dense(100, activation='relu', name='fc2'))
    # Output class is 5 because we used to_categorical(y, num_classes=5)
    model.add(Dense(5, activation='softmax', name='output')) 
    
    optimizer = Adam(learning_rate=0.001) 
    model.compile(optimizer, loss='categorical_crossentropy', metrics=['accuracy'])
    
    text.insert(END, "\nTraining DCNN Model... 🧠 Please wait (50 epochs)...\n")
    main.update()
    
    model.fit(X_train, y_train, verbose=0, batch_size=5, epochs=50) 

    results = model.evaluate(X_test, y_test, verbose=0)
    
    acc = results[1] * 100 
    
    text.insert(END, "\nDCNN Algorithm Complete.\n")
    text.insert(END, f"DCNN Test Accuracy: {acc:.2f}%\n")

def runPredict():
    global model
    if model is None:
        messagebox.showerror("Error", "Please run 'Run DCNN Algorithm' first.")
        return
        
    filename = filedialog.askopenfilename(initialdir="Dataset", title="Select Test Data CSV")
    if not filename:
        return
        
    test = pd.read_csv(filename)
    # Assuming test data has the same 10 features (columns 0 to 9)
    test_data = test.iloc[:, 0:10].values 
    
    prediction_probabilities = model.predict(test_data)
    predict_classes = np.argmax(prediction_probabilities, axis=1) 
    
    text.delete('1.0', END)
    text.insert(END, f"Predicting Ground Water Level for {len(test_data)} samples:\n\n")

    # Mapping based on the original preprocessing map: {'EXCESS':1, 'SEMICRITICAL':2, 'MODERATED':3, 'CRITICAL':4}
    # NOTE: The messages were slightly different in the original code, I'm using the original labels for clarity.
    level_map = {
        1: "EXCESS (High Water Level)", 
        2: "SEMICRITICAL (Warning Level)", 
        3: "MODERATED (Normal/Safe Level)", 
        4: "CRITICAL (Low/Dangerous Level)"
    }
    
    for i in range(len(test_data)):
        class_label = predict_classes[i]
        
        msg = level_map.get(class_label, "Unknown/Unclassified State (Class 0 or out of range)")

        text.insert(END, f"Sample {i+1} Features: {test_data[i]}\n")
        text.insert(END, f"Prediction: {msg}\n\n")

def runGraph():
    global r_acc, acc
    if r_acc == 0.0 and acc == 0.0:
        messagebox.showerror("Error", "Please run Random Forest and DCNN algorithms first to calculate accuracies.")
        return

    bars = ['Random Forest', 'DCNN']
    height = [r_acc, acc]
    y_pos = np.arange(len(bars))
    
    plt.figure(figsize=(7, 5))
    plt.bar(y_pos, height, color=['#3498DB', '#E74C3C']) # Blue for RF, Red for DCNN
    plt.xticks(y_pos, bars)
    plt.ylabel('Accuracy (%)')
    plt.title('Accuracy Comparison: Random Forest vs. DCNN')
    plt.ylim(0, 105)
    
    for i, h in enumerate(height):
        plt.text(y_pos[i], h + 1, f'{h:.2f}%', ha='center', va='bottom', fontsize=10)
        
    plt.show()

# ====================================================================
# --- REVISED GUI COMPONENTS (Modern Dark Theme) ---
# ====================================================================

# Define a professional color palette
COLOR_BG_MAIN = '#2C3E50'  # Dark Slate Gray (Main Background)
COLOR_BG_HEADER = '#34495E'  # Darker Slate Gray (Title Bar)
COLOR_FG_HEADER = 'white'
COLOR_ACCENT_BUTTON = '#1ABC9C'  # Turquoise (Primary Button Color)
COLOR_FG_BUTTON = 'white'
COLOR_BG_TEXT = '#ECF0F1' # Light Gray (Text Area Background)
COLOR_FG_TEXT = '#2C3E50'
COLOR_PREDICT_BUTTON = '#F39C12' # Orange
COLOR_GRAPH_BUTTON = '#E74C3C' # Red

# Configure the main window background
main.config(bg=COLOR_BG_MAIN)

# Title Bar
font_title = ('Arial', 20, 'bold')
title = Label(main, text='Groundwater Level Prediction: Hybrid ML & DCNN')
title.config(bg=COLOR_BG_HEADER, fg=COLOR_FG_HEADER)
title.config(font=font_title)
title.config(height=2, width=80)
title.place(x=0, y=0)

# Button Styling
font_button = ('Arial', 12, 'bold')
button_options = {
    'bg': COLOR_ACCENT_BUTTON,
    'fg': COLOR_FG_BUTTON,
    'font': font_button,
    'width': 35,
    'height': 2,
    'activebackground': '#16A085', # Darker shade on click
    'relief': RAISED # Give the button a 3D effect
}

# --- Button Layout (Structured 3-Column Grid) ---
y_start = 120
x_col1 = 50
x_col2 = 450
x_col3 = 850
y_spacing = 80 # Increased spacing for better separation

# Row 1
uploadButton = Button(main, text="1. Load Ground Water Dataset", command=upload, **button_options)
uploadButton.place(x=x_col1, y=y_start)

exploreButton = Button(main, text="2. Generate Train & Test Model", command=preprocess, **button_options)
exploreButton.place(x=x_col2, y=y_start)

processButton = Button(main, text="3. Run Random Forest Algorithm", command=runRForest, **button_options)
processButton.place(x=x_col3, y=y_start)

# Row 2 (y_start + y_spacing)
y_start += y_spacing

# Copy button options to change the color for specific steps
dcnn_button_options = button_options.copy()
dcnn_button_options['bg'] = '#3498DB' # Light Blue for DCNN
dcnn_button_options['activebackground'] = '#2980B9'

SVMButton = Button(main, text="4. Run DCNN Algorithm", command=runDCNN, **dcnn_button_options)
SVMButton.place(x=x_col1, y=y_start)

predict_button_options = button_options.copy()
predict_button_options['bg'] = COLOR_PREDICT_BUTTON # Orange for Prediction
predict_button_options['activebackground'] = '#F1C40F'

rlButton = Button(main, text="5. Upload Test Data & Predict Water Level", command=runPredict, **predict_button_options)
rlButton.place(x=x_col2, y=y_start)

graph_button_options = button_options.copy()
graph_button_options['bg'] = COLOR_GRAPH_BUTTON # Red for Comparison
graph_button_options['activebackground'] = '#C0392B'

ComparisionButton = Button(main, text="6. Accuracy Graph (RF vs DCNN)", command=runGraph, **graph_button_options)
ComparisionButton.place(x=x_col3, y=y_start)


# Text area for output (Console-like look)
font_text = ('Consolas', 11)
# Use a width that fills the space neatly
text_width = 150 
text_x = 50 # Start aligned with the buttons
text_y = y_start + y_spacing + 30 # Place below the second row of buttons

text = Text(main, height=20, width=text_width)
scroll = Scrollbar(text)
text.configure(yscrollcommand=scroll.set)

# Configure text area style
text.config(
    bg=COLOR_BG_TEXT,
    fg=COLOR_FG_TEXT,
    font=font_text,
    padx=10,
    pady=10,
    relief=SUNKEN # Gives a recessed, 'console' look
)

# Place the text area
text.place(x=text_x, y=text_y) 

main.mainloop()