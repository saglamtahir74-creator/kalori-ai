from flask import Flask, jsonify, request
import numpy as np
from PIL import Image
import tensorflow as tf

app = Flask(__name__)

model = tf.keras.models.load_model("food_model.keras")

with open("labels.txt", "r", encoding="utf-8") as f:
    class_names = [line.strip() for line in f.readlines()]

nutrition = {
    "pizza": {"kalori": 266, "protein": 11, "karb": 33, "yag": 10, "default_unit": "orta boy dilim"},
    "patates_kizartmasi": {"kalori": 312, "protein": 3.4, "karb": 41, "yag": 15, "default_unit": "porsiyon (155 g)"},
    "pirinc_pilavi": {"kalori": 195, "protein": 4, "karb": 42, "yag": 0.5, "default_unit": "porsiyon (150 g)"},
    "spagetti": {"kalori": 180, "protein": 6, "karb": 30, "yag": 4, "default_unit": "porsiyon (180 g)"},
    "hamburger": {"kalori": 295, "protein": 17, "karb": 30, "yag": 12, "default_unit": "adet"},
    "lahmacun": {"kalori": 330, "protein": 14, "karb": 38, "yag": 13, "default_unit": "adet"},
    "sushi": {"kalori": 45, "protein": 2, "karb": 7, "yag": 1, "default_unit": "adet"},
    "donut": {"kalori": 260, "protein": 4, "karb": 31, "yag": 14, "default_unit": "adet"},
    "cheesecake": {"kalori": 320, "protein": 6, "karb": 28, "yag": 22, "default_unit": "dilim"},
    "muz": {"kalori": 105, "protein": 1.3, "karb": 27, "yag": 0.4, "default_unit": "adet"},
    "haslanmis_yumurta": {"kalori": 78, "protein": 6.3, "karb": 0.6, "yag": 5.3, "default_unit": "adet"},
    "biftek": {"kalori": 250, "protein": 26, "karb": 0, "yag": 15, "default_unit": "porsiyon (150 g)"},
    "sezar_salata": {"kalori": 220, "protein": 10, "karb": 12, "yag": 15, "default_unit": "porsiyon"},
}

unit_multipliers = {
    "pizza": {"kucuk": 0.75, "orta": 1.0, "buyuk": 1.35, "dilim": 1.0},
    "patates_kizartmasi": {"g": 1.0, "porsiyon_155": 1.0, "kase": 1.2},
    "pirinc_pilavi": {"g": 1.0, "porsiyon_150": 1.0, "kase": 1.2},
    "spagetti": {"g": 1.0, "porsiyon_180": 1.0, "kase": 1.1},
    "hamburger": {"adet": 1.0, "kucuk": 0.75, "orta": 1.0, "buyuk": 1.35},
    "lahmacun": {"adet": 1.0, "yarim": 0.5},
    "sushi": {"adet": 1.0, "porsiyon_8": 8.0},
    "donut": {"adet": 1.0, "yarim": 0.5},
    "cheesecake": {"dilim": 1.0, "yarim_dilim": 0.5},
    "muz": {"adet": 1.0, "yarim": 0.5},
    "haslanmis_yumurta": {"adet": 1.0},
    "biftek": {"g": 1.0, "porsiyon_150": 1.0},
    "sezar_salata": {"porsiyon": 1.0, "yarim_porsiyon": 0.5, "buyuk_porsiyon": 1.4},
}

gram_reference = {
    "patates_kizartmasi": 155,
    "pirinc_pilavi": 150,
    "spagetti": 180,
    "biftek": 150,
}


def calculate_values(food_name, selected_unit=None, amount=1):
    if food_name not in nutrition:
        raise KeyError(food_name)

    data = nutrition[food_name]

    kalori = data["kalori"]
    protein = data["protein"]
    karb = data["karb"]
    yag = data["yag"]

    if not selected_unit:
        if food_name == "pizza":
            selected_unit = "orta"
        elif food_name == "patates_kizartmasi":
            selected_unit = "porsiyon_155"
        elif food_name == "pirinc_pilavi":
            selected_unit = "porsiyon_150"
        elif food_name == "spagetti":
            selected_unit = "porsiyon_180"
        elif food_name == "biftek":
            selected_unit = "porsiyon_150"
        elif food_name == "sezar_salata":
            selected_unit = "porsiyon"
        else:
            selected_unit = "adet"

    if selected_unit == "g":
        ref_gram = gram_reference[food_name]
        multiplier = amount / ref_gram
    else:
        multiplier = unit_multipliers.get(food_name, {}).get(selected_unit, 1.0) * amount

    return {
        "kalori": round(kalori * multiplier, 2),
        "protein": round(protein * multiplier, 2),
        "karbonhidrat": round(karb * multiplier, 2),
        "yag": round(yag * multiplier, 2),
    }


@app.route("/")
def home():
    return "Kalori AI çalışıyor 🚀"


@app.route("/predict-image", methods=["POST"])
def predict_image():
    file = request.files.get("image")

    if not file:
        return jsonify({"hata": "Görsel alınamadı"}), 400

    img = Image.open(file).convert("RGB")
    img = img.resize((224, 224))

    img_array = np.array(img, dtype=np.float32)
    img_array = np.expand_dims(img_array, axis=0)

    predictions = model.predict(img_array, verbose=0)
    predicted_index = int(np.argmax(predictions[0]))
    predicted_label = class_names[predicted_index]
    confidence = float(np.max(predictions[0]) * 100)

    if predicted_label not in nutrition:
        return jsonify({
            "hata": f"{predicted_label} için besin değeri app.py içinde yok"
        }), 400

    values = calculate_values(predicted_label)

    return jsonify({
        "yemek": predicted_label,
        "kalori": values["kalori"],
        "protein": values["protein"],
        "karbonhidrat": values["karbonhidrat"],
        "yag": values["yag"],
        "dogruluk": round(confidence, 2),
        "varsayilan_birim": nutrition[predicted_label]["default_unit"]
    })


@app.route("/recalculate", methods=["POST"])
def recalculate():
    body = request.get_json()

    food_name = body.get("yemek")
    selected_unit = body.get("birim")
    amount = float(body.get("miktar", 1))

    if food_name not in nutrition:
        return jsonify({"hata": "Yemek bulunamadı"}), 400

    values = calculate_values(food_name, selected_unit, amount)

    return jsonify({
        "yemek": food_name,
        "kalori": values["kalori"],
        "protein": values["protein"],
        "karbonhidrat": values["karbonhidrat"],
        "yag": values["yag"]
    })


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)