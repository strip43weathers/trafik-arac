import ast
import os
import torch
from PIL import Image, ImageDraw
from transformers import (
    Qwen2_5_VLForConditionalGeneration,
    AutoProcessor,
    BitsAndBytesConfig,
)


class Qwen2_5VL:
    def __init__(self, model_name, device_map="cuda:0", use_4bit=True):
        self.model_name = model_name
        self.device_map = device_map
        self.max_new_tokens = 512

        if use_4bit:
            bnb_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.bfloat16,
                bnb_4bit_use_double_quant=True,
            )
            self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
                model_name,
                quantization_config=bnb_config,
                device_map=device_map,
                use_kernels=False,
            )
        else:
            self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
                model_name,
                torch_dtype=torch.bfloat16,
                device_map=device_map,
                use_kernels=False,
            )

        self.processor = AutoProcessor.from_pretrained(model_name)

    def inference_image(self, query, image_path, max_width=1280, max_height=720):
        image = Image.open(image_path).convert("RGB")

        width, height = image.size
        if width > max_width or height > max_height:
            ratio = min(max_width / width, max_height / height)
            new_width = int(width * ratio)
            new_height = int(height * ratio)
            image = image.resize((new_width, new_height))

        conversation = [
            {
                "role": "user",
                "content": [
                    {"type": "image"},
                    {"type": "text", "text": query},
                ],
            }
        ]

        text_prompt = self.processor.apply_chat_template(
            conversation, add_generation_prompt=True
        )
        inputs = self.processor(
            text=[text_prompt], images=[image], padding=True, return_tensors="pt"
        ).to("cuda")

        with torch.inference_mode():
            output_ids = self.model.generate(
                **inputs, max_new_tokens=self.max_new_tokens
            )

        generated_ids = [
            out_ids[len(in_ids):]
            for in_ids, out_ids in zip(inputs.input_ids, output_ids)
        ]
        output_text = self.processor.batch_decode(
            generated_ids,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=True,
        )
        return output_text[0]


def draw_normalized_bboxes(image_path, model_output, save_path="output_result.jpg"):
    start = model_output.find("{")
    end = model_output.rfind("}") + 1
    if start == -1 or end == 0:
        print("Çıktıda çizilecek koordinat sözlüğü bulunamadı.")
        return

    try:
        detections = ast.literal_eval(model_output[start:end])
    except Exception as e:
        print(f"Koordinatlar ayrıştırılamadı: {e}")
        return

    image = Image.open(image_path).convert("RGB")
    width, height = image.size
    draw = ImageDraw.Draw(image)

    box_count = 0
    for label, boxes in detections.items():
        for (xmin, ymin, xmax, ymax) in boxes:
            x1 = int(xmin * width)
            y1 = int(ymin * height)
            x2 = int(xmax * width)
            y2 = int(ymax * height)

            draw.rectangle([x1, y1, x2, y2], outline="red", width=3)
            draw.text((x1, max(0, y1 - 12)), label, fill="red")
            box_count += 1

    image.save(save_path)
    print(f"{box_count} kutu çizildi -> {os.path.abspath(save_path)}")


if __name__ == "__main__":
    script_dir = os.path.dirname(os.path.abspath(__file__))
    model_name = r"C:\Users\Furkan\Desktop\staj4\models\Qwen2.5-VL-3B-Instruct-Traffic"

    print("Model GPU'ya yükleniyor...")
    sft_model = Qwen2_5VL(model_name, device_map="cuda:0", use_4bit=True)

    '''
    # 1. TEST: Araç tespiti ve görsel üzerine kutu çizme
    img_highway = os.path.join(
        script_dir,
        "test_images",
        "20230526_sweep_09e8c8a7-06cd-4334-8e85-ea531eee934f_80.jpg",
    )
    print("\n[1/2] Araç konumları bulunuyor...")
    loc_result = sft_model.inference_image(
        "localize all vehicles, output bounding bboxes.", img_highway
    )
    print("Çıktı:", loc_result)
    draw_normalized_bboxes(img_highway, loc_result, save_path="output_result.jpg")
    
    '''

    # 2. TEST: Olay / sahne analizi (yola dökülme senaryosu)
    img_spill = os.path.join(
        script_dir,
        "test_images",
        "a.jpg",
    )
    print("\n[2/2] Olay analizi yapılıyor...")
    scene_result = sft_model.inference_image(
        "It has been reported that there is a vehicle stopped in the left corner. Is that correct?",
        img_spill,
    )
    print("Sahne Analizi:", scene_result)
