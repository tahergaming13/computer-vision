from tensorflow.keras.models import load_model, save_model # type: ignore

# 1. Try to load without compiling
model = load_model("gesture_recognition_model.h5", compile=False)

# 2. Save it again in the new Keras format
save_model(model, "gesture_recognition_model_fixed.keras")

print("✅ Saved fixed model as gesture_recognition_model_fixed.keras")
