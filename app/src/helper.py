import numpy as np
from ai_edge_litert.interpreter import Interpreter
from PIL import Image
from pathlib import Path
from .load_model import connecting_to_client, get_blob

MODEL_PATH = Path(__file__).resolve().parent.parent.parent

TFLITE_PATH = MODEL_PATH / "model/mobilenetv4_conv_medium.e500_r256_in1k_float32.tflite"
IMAGENET_CLASS_PATH = MODEL_PATH / "model/imagenet_classes.txt"

def read_imagenet_classes():
    with open(str(IMAGENET_CLASS_PATH), 'r') as f:
        labels = f.readlines()

    return labels

def image_preprocess(image):
    img_dimension = (256,256)

    image = image.convert("RGB")
    image = image.resize(img_dimension, Image.BICUBIC)

    image = np.array(image, dtype=np.float32)

    # Reposition
    image = np.expand_dims(image, axis=-1)
    image = np.rollaxis(image, 3)

    # Standarization
    mean_pretrained_cfg = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std_pretrained_cfg = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    image_stn = np.array((image / 255.0) - mean_pretrained_cfg) / std_pretrained_cfg

    return image_stn

def load_model(model_interpreter):
    interpreter = Interpreter(model_path=str(TFLITE_PATH))
    interpreter.allocate_tensors()

    return interpreter

def predict_in_tfl(image, model_interpreter):
    # Get the model contract
    inpt_cntrct = model_interpreter.get_input_details()[0]
    outpt_cntrct = model_interpreter.get_output_details()[0]

    image_stn = image_preprocess(image)

    # set to tensor
    model_interpreter.set_tensor(inpt_cntrct['index'], image_stn)
    model_interpreter.invoke() # returning numpy

    # get tensor
    logits = model_interpreter.get_tensor(outpt_cntrct['index'])
    exp_logits = np.exp(logits - np.max(logits, axis=1, keepdims=True))
    probabilities = exp_logits / exp_logits.sum(axis=1, keepdims=True)

    indices = np.argsort(-probabilities, axis=1)[:, :5]
    scores = np.take_along_axis(probabilities, indices, axis=1)

    labels = read_imagenet_classes()
    index_to_labels = {index: cls_.strip() for index, cls_ in enumerate(labels)}

    response_in_json = [f"{index_to_labels[idx]}:{float(score)*100:.2f}"
                        for idx, score in 
                        zip(indices[0], scores[0])]
    print(response_in_json)

    return response_in_json



    


