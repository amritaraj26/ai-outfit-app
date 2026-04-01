import streamlit as st
import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.multioutput import MultiOutputClassifier
st.set_page_config(page_title="AI Outfit App", page_icon="👗", layout="centered")


# Load data
df = pd.read_csv("Aifashion.csv")

# Encoding
le_dict = {}
for col in df.columns:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col])
    le_dict[col] = le

# Features & Labels
X = df[['Gender','Color','Occasion','Season','SkinTone']]
y = df[['Top','Bottom','Footwear','Accessories']]

# Model
model = MultiOutputClassifier(RandomForestClassifier(n_estimators=100))
model.fit(X, y)
outfit_images = {
    "Pink Top": "https://source.unsplash.com/200x200/?pink-top",
    "Skirt": "https://source.unsplash.com/200x200/?skirt",
    "Heels": "https://source.unsplash.com/200x200/?heels",
    "Earrings": "https://source.unsplash.com/200x200/?earrings",
    "Jeans": "https://source.unsplash.com/200x200/?jeans",
    "Black Blazer": "https://source.unsplash.com/200x200/?blazer",
}

# UI
st.markdown("<h1 style='text-align: center; color: #ff4b4b;'>👗 AI Outfit Stylist</h1>", unsafe_allow_html=True)

# Button style
st.markdown("""
<style>
.stButton>button {
    background-color: #ff4b4b;
    color: white;
    border-radius: 10px;
    height: 50px;
    width: 100%;
    font-size: 18px;
}
</style>
""", unsafe_allow_html=True)

st.subheader("📝 Enter Your Preferences")

gender = st.selectbox("Gender", le_dict['Gender'].classes_)
color = st.selectbox("Color", le_dict['Color'].classes_)
occasion = st.selectbox("Occasion", le_dict['Occasion'].classes_)
season = st.selectbox("Season", le_dict['Season'].classes_)
skintone = st.selectbox("Skin Tone", le_dict['SkinTone'].classes_)

if st.button("✨ Get Outfit"):
    
    sample = [[
        le_dict['Gender'].transform([gender])[0],
        le_dict['Color'].transform([color])[0],
        le_dict['Occasion'].transform([occasion])[0],
        le_dict['Season'].transform([season])[0],
        le_dict['SkinTone'].transform([skintone])[0]
    ]]

    with st.spinner("Styling you... 💃"):
       pred = model.predict(sample)
    
    
    top = le_dict['Top'].inverse_transform([pred[0][0]])[0]
    bottom = le_dict['Bottom'].inverse_transform([pred[0][1]])[0]
    footwear = le_dict['Footwear'].inverse_transform([pred[0][2]])[0]
    accessories = le_dict['Accessories'].inverse_transform([pred[0][3]])[0]



    st.markdown("## ✨ Your Perfect Outfit ✨")
    

    col1, col2 = st.columns(2)

    with col1:
        st.image(outfit_images.get(top, "https://source.unsplash.com/200x200/?clothes"))
        st.write(f"👕 {top}")

        st.image(outfit_images.get(bottom, "https://source.unsplash.com/200x200/?pants"))
        st.write(f"👖 {bottom}")

    with col2:
        st.image(outfit_images.get(footwear, "https://source.unsplash.com/200x200/?shoes"))
        st.write(f"👟 {footwear}")

        st.image(outfit_images.get(accessories, "https://source.unsplash.com/200x200/?fashion"))
        st.write(f"👜 {accessories}")

    

