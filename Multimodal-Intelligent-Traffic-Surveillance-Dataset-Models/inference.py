import argparse
import ast
import json
import re
import time
from pathlib import Path
from typing import Any, Optional, Sequence, Tuple, Union

import numpy as np
import torch
from PIL import Image, ImageDraw
from transformers import (
    AutoProcessor,
    BitsAndBytesConfig,
    Qwen2_5_VLForConditionalGeneration,
)

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
DEFAULT_RELATIVE_MODEL_PATH = Path("models") / "Qwen2.5-VL-3B-Instruct-Traffic"
DEFAULT_TEST_IMAGE = Path("test_images") / "a.jpg"

ALLOWED_EVENT_TYPES: Tuple[str, ...] = (
    "normal_traffic",
    "stopped_vehicle",
    "accident",
    "fire_smoke",
    "debris",
    "congestion",
    "other",
)

ImageInput = Union[str, Path, Image.Image, np.ndarray]


def resolve_model_path(model_arg: Union[str, Path]) -> str:
    """Model yolunu mevcut çalışma dizinine veya proje kök dizinine göre çözer."""
    candidate = Path(model_arg)
    if candidate.exists():
        return str(candidate.resolve())

    if not candidate.is_absolute():
        root_candidate = PROJECT_ROOT / candidate
        if root_candidate.exists():
            return str(root_candidate.resolve())

    # HuggingFace / ModelScope repo kimliği verilmişse olduğu gibi döndür
    return str(model_arg)


def resolve_image_path(image_arg: Union[str, Path]) -> Path:
    """Görsel yolunu çalışma dizini, proje kökü veya betik dizinine göre çözer."""
    candidate = Path(image_arg)
    if candidate.exists():
        return candidate.resolve()

    if not candidate.is_absolute():
        for base_dir in (PROJECT_ROOT, SCRIPT_DIR):
            alt_candidate = base_dir / candidate
            if alt_candidate.exists():
                return alt_candidate.resolve()

    raise FileNotFoundError(f"Görsel dosyası bulunamadı: {image_arg}")


def load_pil_image(image_input: ImageInput, bgr_to_rgb: bool = True) -> Image.Image:
    """
    Dosya yolu (str/Path), PIL.Image.Image veya OpenCV/NumPy ndarray girdisini
    diske yazmaya gerek kalmadan RGB formatında PIL.Image nesnesine dönüştürür.
    """
    raw_input: Any = image_input
    if isinstance(raw_input, Image.Image):
        return raw_input.convert("RGB")

    if isinstance(raw_input, (str, Path)):
        resolved_path = resolve_image_path(raw_input)
        with Image.open(resolved_path) as img:
            return img.convert("RGB")

    if isinstance(raw_input, np.ndarray):
        arr = raw_input
        if arr.ndim not in (2, 3):
            raise ValueError(
                f"Desteklenmeyen ndarray boyutu: {arr.shape}. (H, W) veya (H, W, C) bekleniyor."
            )

        if np.issubdtype(arr.dtype, np.floating):
            max_val = float(np.nanmax(arr)) if arr.size > 0 else 1.0
            if max_val <= 1.0:
                arr = np.clip(arr * 255.0, 0, 255).astype(np.uint8)
            else:
                arr = np.clip(arr, 0, 255).astype(np.uint8)
        elif arr.dtype != np.uint8:
            arr = np.clip(arr, 0, 255).astype(np.uint8)

        if arr.ndim == 2:
            return Image.fromarray(arr).convert("RGB")

        channels = arr.shape[2]
        if channels == 1:
            return Image.fromarray(arr[:, :, 0]).convert("RGB")
        if channels == 3:
            rgb_arr = np.ascontiguousarray(arr[:, :, ::-1]) if bgr_to_rgb else arr
            return Image.fromarray(rgb_arr, mode="RGB")
        if channels == 4:
            rgb_arr = (
                np.ascontiguousarray(arr[:, :, [2, 1, 0]])
                if bgr_to_rgb
                else np.ascontiguousarray(arr[:, :, :3])
            )
            return Image.fromarray(rgb_arr, mode="RGB")

        raise ValueError(f"Desteklenmeyen kanal sayısı: {channels}")

    raise TypeError(
        f"Desteklenmeyen görüntü tipi: {type(image_input).__name__}. "
        "str, Path, PIL.Image.Image veya numpy.ndarray kullanın."
    )


def _strip_markdown_fences(text: str) -> str:
    """Metin içindeki ```json ... ``` gibi kod bloklarını temizler."""
    cleaned = text.strip()
    fence_match = re.search(r"```(?:json|python)?\s*(.*?)```", cleaned, flags=re.DOTALL | re.IGNORECASE)
    if fence_match:
        return fence_match.group(1).strip()
    return cleaned


def _coerce_bool(value: Any) -> Optional[bool]:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)) and value in (0, 1):
        return bool(value)
    if isinstance(value, str):
        norm = value.strip().lower()
        if norm in {"true", "yes", "1", "confirmed", "correct", "evet", "dogru", "doğru"}:
            return True
        if norm in {"false", "no", "0", "unconfirmed", "incorrect", "hayir", "hayır", "yanlis", "yanlış"}:
            return False
    return None


def _infer_event_type_from_text(text: str, default_type: str = "other") -> str:
    lowered = text.strip().lower()

    # Cümle açıkça olay olmadığını / normal trafiği ifade ediyorsa yanlış pozitif anahtar kelime eşleşmesini önle
    leading_affirm = bool(re.match(r"^(yes\b|correct\b|true\b|confirmed\b|evet\b)", lowered))
    negated_only = bool(
        not leading_affirm
        and re.search(
            r"\b(no signs? of|does not show any|no indication of|without any|nothing abnormal|traffic is normal|flowing normally|moving smoothly)\b",
            lowered,
        )
        and not re.search(
            r"\b(there is a|shows a|parked on|stopped on|spilled|blocking|visible|detected)\b",
            lowered,
        )
    )
    if negated_only:
        return "normal_traffic"

    keyword_map = [
        (("stopped", "parked", "stationary", "shoulder", "duran", "park", "emniyet şeridi"), "stopped_vehicle"),
        (("accident", "crash", "collision", "overturn", "rollover", "kaza", "çarpışma", "devril"), "accident"),
        (("smoke", "fire", "flame", "burning", "yangın", "duman", "alev"), "fire_smoke"),
        (("spill", "debris", "cargo", "obstacle", "fallen", "litter", "dökül", "saçıl", "engel"), "debris"),
        (("congestion", "traffic jam", "heavy traffic", "dense traffic", "queue", "yoğun", "tıkanık", "kuyruk"), "congestion"),
        (("construction", "roadwork", "cone", "barrier", "wrong way", "yol çalışması", "duba", "ters yön"), "other"),
        (("normal", "clear", "free flow", "akıcı", "olağan"), "normal_traffic"),
    ]
    for keywords, event_name in keyword_map:
        if any(k in lowered for k in keywords):
            return event_name
    return default_type if default_type in ALLOWED_EVENT_TYPES else "other"


def _normalize_event_type(
    raw_value: Any,
    fallback_text: str = "",
    default_type: str = "other",
) -> str:
    """
    Modelin ürettiği event_type değerini yalnızca izin verilen sabit değerlerden birine eşler:
    normal_traffic, stopped_vehicle, accident, fire_smoke, debris, congestion, other.
    """
    synonym_map = {
        "normal": "normal_traffic",
        "clear": "normal_traffic",
        "clear_traffic": "normal_traffic",
        "free_flow": "normal_traffic",
        "smooth_traffic": "normal_traffic",
        "none": "normal_traffic",
        "no_event": "normal_traffic",
        "stopped": "stopped_vehicle",
        "parked": "stopped_vehicle",
        "parked_vehicle": "stopped_vehicle",
        "stationary_vehicle": "stopped_vehicle",
        "illegal_parking": "stopped_vehicle",
        "breakdown": "stopped_vehicle",
        "crash": "accident",
        "collision": "accident",
        "traffic_accident": "accident",
        "car_crash": "accident",
        "overturn": "accident",
        "fire": "fire_smoke",
        "smoke": "fire_smoke",
        "fire_or_smoke": "fire_smoke",
        "flame": "fire_smoke",
        "road_spill": "debris",
        "spill": "debris",
        "spills": "debris",
        "cargo_spill": "debris",
        "road_debris": "debris",
        "obstacle": "debris",
        "cargo": "debris",
        "traffic_jam": "congestion",
        "jam": "congestion",
        "heavy_traffic": "congestion",
        "dense_traffic": "congestion",
        "slow_traffic": "congestion",
        "traffic_congestion": "congestion",
        "construction": "other",
        "roadwork": "other",
        "wrong_way": "other",
        "weather": "other",
        "unknown": "other",
    }

    if isinstance(raw_value, str) and raw_value.strip():
        norm = re.sub(r"[\s\-/]+", "_", raw_value.strip().lower()).strip("\"'.,;|")
        if norm in ALLOWED_EVENT_TYPES:
            return norm
        if norm in synonym_map:
            return synonym_map[norm]

        matched = [t for t in ALLOWED_EVENT_TYPES if t in norm]
        if len(matched) == 1:
            return matched[0]

    if fallback_text.strip():
        return _infer_event_type_from_text(fallback_text, default_type=default_type)

    return default_type if default_type in ALLOWED_EVENT_TYPES else "other"


def _normalize_confidence(value: Any) -> str:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        score = float(value)
        if score > 1.0:
            score = score / 100.0
        if score >= 0.75:
            return "high"
        if score >= 0.45:
            return "medium"
        return "low"
    if isinstance(value, str) and value.strip():
        norm = value.strip().lower()
        if norm in {"high", "medium", "low"}:
            return norm
        return value.strip()
    return "medium"


def _parse_verification_output(
    raw_text: str,
    alert_description: Optional[str] = None,
    *,
    is_general_scan: bool = False,
) -> Tuple[dict[str, Any], bool]:
    """
    Modelin doğrulama çıktısını JSON/dict olarak ayrıştırır.
    Model geçerli JSON üretemezse çökmeyen güvenli fallback mekanizması uygular.
    Dönüş: (sonuç_sözlüğü, fallback_kullanıldı_mı)
    """
    alert_text = (alert_description or "").strip()
    cleaned = _strip_markdown_fences(raw_text)
    parsed_dict: Optional[dict[str, Any]] = None

    obj_start = cleaned.find("{")
    obj_end = cleaned.rfind("}") + 1
    if obj_start != -1 and obj_end > obj_start:
        candidate = cleaned[obj_start:obj_end]
        # 1. Standart JSON ayrıştırma
        for attempt in (candidate, re.sub(r",\s*([}\]])", r"\1", candidate)):
            try:
                loaded = json.loads(attempt)
                if isinstance(loaded, dict):
                    parsed_dict = loaded
                    break
            except Exception:
                pass

        # 2. Python dict literal ayrıştırma (tek tırnak / True / False durumları için)
        if parsed_dict is None:
            py_candidate = re.sub(r"\btrue\b", "True", candidate, flags=re.IGNORECASE)
            py_candidate = re.sub(r"\bfalse\b", "False", py_candidate, flags=re.IGNORECASE)
            py_candidate = re.sub(r"\bnull\b", "None", py_candidate, flags=re.IGNORECASE)
            try:
                loaded = ast.literal_eval(py_candidate)
                if isinstance(loaded, dict):
                    parsed_dict = loaded
            except Exception:
                pass

    if parsed_dict is not None:
        confirmed_val = _coerce_bool(parsed_dict.get("confirmed"))
        explanation_val = str(parsed_dict.get("explanation") or "").strip() or raw_text.strip()
        exp_lower = explanation_val.lower()

        if is_general_scan:
            event_type_val = _normalize_event_type(
                parsed_dict.get("event_type"),
                fallback_text=explanation_val,
                default_type="normal_traffic",
            )
            if event_type_val == "other":
                refined = _infer_event_type_from_text(explanation_val, default_type="other")
                if refined in ALLOWED_EVENT_TYPES:
                    event_type_val = refined

            if event_type_val == "normal_traffic":
                confirmed_val = False
            elif event_type_val in {"stopped_vehicle", "accident", "fire_smoke", "debris", "congestion"}:
                confirmed_val = True
            elif confirmed_val is None:
                confirmed_val = False
        else:
            # İhbar doğrulama modu:
            # 1) Sadece cümle başı açıkça olumsuzsa mevcut confirmed_val değerini False olarak ez.
            # 2) re.search tabanlı ret kalıplarını yalnızca confirmed_val is None ise (ve cümle başı olumlu değilse) devreye al.
            leading_denial = bool(
                re.match(r"^(no\b|incorrect\b|false\b|hayır\b|hayir\b)", exp_lower)
            )
            leading_affirm = bool(
                re.match(r"^(yes\b|correct\b|true\b|confirmed\b|evet\b)", exp_lower)
            )
            body_denial = bool(
                re.search(
                    r"\b(does not show any|no indication of|no signs? of|not visible|no accident|no crash|no fire|no congestion)\b",
                    exp_lower,
                )
            )

            if leading_denial:
                confirmed_val = False
            elif confirmed_val is None:
                if leading_affirm:
                    confirmed_val = True
                elif body_denial:
                    confirmed_val = False
                else:
                    confirmed_val = _infer_confirmation_from_prose(explanation_val)[0]

            default_evt = "other" if confirmed_val else "normal_traffic"
            event_type_val = _normalize_event_type(
                parsed_dict.get("event_type"),
                fallback_text=f"{alert_text} {explanation_val}" if confirmed_val else explanation_val,
                default_type=default_evt,
            )
            if confirmed_val and event_type_val == "normal_traffic":
                alert_evt = _infer_event_type_from_text(alert_text, default_type="normal_traffic")
                if alert_evt != "normal_traffic":
                    event_type_val = alert_evt

        confidence_val = _normalize_confidence(parsed_dict.get("confidence", "medium"))
        return (
            {
                "confirmed": bool(confirmed_val),
                "event_type": event_type_val,
                "confidence": confidence_val,
                "explanation": explanation_val,
            },
            False,
        )

    # 3. Doğal dil / bozuk çıktı için güvenli Fallback mekanizması
    explanation_fallback = raw_text.strip() or "Model boş yanıt döndürdü."
    if is_general_scan:
        event_type_fallback = _infer_event_type_from_text(
            explanation_fallback, default_type="normal_traffic"
        )
        confirmed_fallback = event_type_fallback != "normal_traffic"
        confidence_fallback = "medium" if raw_text.strip() else "low"
    else:
        confirmed_fallback, confidence_fallback = _infer_confirmation_from_prose(raw_text)
        default_evt = "other" if confirmed_fallback else "normal_traffic"
        event_type_fallback = _infer_event_type_from_text(
            f"{alert_text} {raw_text}" if confirmed_fallback else raw_text,
            default_type=default_evt,
        )

    return (
        {
            "confirmed": confirmed_fallback,
            "event_type": event_type_fallback,
            "confidence": confidence_fallback,
            "explanation": explanation_fallback,
        },
        True,
    )


def _infer_confirmation_from_prose(text: str) -> Tuple[bool, str]:
    """Düz metin yanıtlardan ihbar doğrulama durumunu güvenli biçimde tahmin eder."""
    lowered = text.strip().lower()
    if not lowered:
        return False, "low"

    # Cümle başındaki net onay / ret ifadeleri
    leading_negative = re.match(
        r"^(no\b|not\b|incorrect\b|false\b|hayır\b|hayir\b|yanlış\b|yanlis\b|there is no\b)",
        lowered,
    )
    if leading_negative:
        return False, "medium"

    leading_positive = re.match(
        r"^(yes\b|correct\b|true\b|confirmed\b|indeed\b|that is correct\b|evet\b|doğru\b|dogru\b)",
        lowered,
    )
    if leading_positive:
        return True, "medium"

    neg_patterns = (
        r"\bnot correct\b",
        r"\bis incorrect\b",
        r"\bno vehicle stopped\b",
        r"\bno accident\b",
        r"\bnot visible\b",
        r"\bcannot be confirmed\b",
        r"\bfalse alarm\b",
        r"\bdoğru değil\b",
        r"\bgörünmüyor\b",
    )
    pos_patterns = (
        r"\bis correct\b",
        r"\bthat's correct\b",
        r"\bcan confirm\b",
        r"\bis confirmed\b",
        r"\bthere is a\b.*\bstopped\b",
        r"\bdoğrulan",
    )

    if any(re.search(pat, lowered) for pat in neg_patterns):
        return False, "medium"
    if any(re.search(pat, lowered) for pat in pos_patterns):
        return True, "medium"

    return False, "low"


class Qwen2_5VL:
    def __init__(
        self,
        model_name: Union[str, Path] = DEFAULT_RELATIVE_MODEL_PATH,
        device_map: str = "cuda:0",
        use_4bit: bool = True,
    ):
        resolved_model = resolve_model_path(model_name)
        self.model_name = resolved_model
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
                resolved_model,
                quantization_config=bnb_config,
                device_map=device_map,
                use_kernels=False,
            )
        else:
            self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
                resolved_model,
                dtype=torch.bfloat16,
                device_map=device_map,
                use_kernels=False,
            )

        self.processor = AutoProcessor.from_pretrained(resolved_model)

    def inference_image(
        self,
        query: str,
        image: Optional[ImageInput] = None,
        max_width: int = 1280,
        max_height: int = 720,
        *,
        image_path: Optional[ImageInput] = None,
        bgr_to_rgb: bool = True,
        max_new_tokens: Optional[int] = None,
        clear_cuda_cache: bool = True,
    ) -> dict[str, Any]:
        """
        Dosya yolu (str/Path) veya bellekteki görüntü (PIL.Image / OpenCV-NumPy ndarray)
        üzerinde VLM çıkarımı yapar, çalışma süresini ölçer ve VRAM önbelleğini temizler.
        """
        target_image = image if image is not None else image_path
        if target_image is None:
            raise ValueError("`image` (veya `image_path`) parametresi boş bırakılamaz.")

        if torch.cuda.is_available():
            torch.cuda.synchronize()
        start_time = time.perf_counter()

        pil_image = load_pil_image(target_image, bgr_to_rgb=bgr_to_rgb)
        orig_width, orig_height = pil_image.size

        if orig_width > max_width or orig_height > max_height:
            ratio = min(max_width / orig_width, max_height / orig_height)
            new_width = max(1, int(orig_width * ratio))
            new_height = max(1, int(orig_height * ratio))
            pil_image = pil_image.resize((new_width, new_height))

        proc_width, proc_height = pil_image.size

        conversation = [
            {
                "role": "user",
                "content": [
                    {"type": "image"},
                    {"type": "text", "text": query},
                ],
            }
        ]

        inputs = None
        output_ids = None
        generated_ids = None

        try:
            text_prompt = self.processor.apply_chat_template(
                conversation, add_generation_prompt=True
            )
            target_device = (
                self.model.device
                if hasattr(self.model, "device")
                else ("cuda" if torch.cuda.is_available() else "cpu")
            )
            inputs = self.processor(
                text=[text_prompt],
                images=[pil_image],
                padding=True,
                return_tensors="pt",
            ).to(target_device)

            tokens_limit = max_new_tokens if max_new_tokens is not None else self.max_new_tokens
            with torch.inference_mode():
                output_ids = self.model.generate(
                    **inputs, max_new_tokens=tokens_limit
                )

            generated_ids = [
                out_ids[len(in_ids):]
                for in_ids, out_ids in zip(inputs.input_ids, output_ids)
            ]
            output_text = self.processor.batch_decode(
                generated_ids,
                skip_special_tokens=True,
                clean_up_tokenization_spaces=False,
            )[0]

            if torch.cuda.is_available():
                torch.cuda.synchronize()
            elapsed_sec = time.perf_counter() - start_time

            return {
                "response": output_text,
                "elapsed_sec": round(elapsed_sec, 4),
                "elapsed_ms": round(elapsed_sec * 1000.0, 2),
                "original_size": (orig_width, orig_height),
                "inference_size": (proc_width, proc_height),
            }
        finally:
            # 8 GB VRAM (RTX 4060) güvenliği için geçici tensör referanslarını serbest bırak
            del inputs, output_ids, generated_ids
            if clear_cuda_cache and torch.cuda.is_available():
                torch.cuda.empty_cache()

    def verify_event(
        self,
        image: ImageInput,
        alert_description: Optional[str] = None,
        *,
        max_width: int = 1280,
        max_height: int = 720,
        bgr_to_rgb: bool = True,
        max_new_tokens: int = 256,
        clear_cuda_cache: bool = True,
    ) -> dict[str, Any]:
        """
        Dış sistemden gelen trafik ihbarını (alert_description) görüntü üzerinde doğrular;
        alert_description boş/None ise görseldeki olası trafik olayını genel olarak analiz eder.
        event_type yalnızca ALLOWED_EVENT_TYPES içindeki sabit değerlerden birini döndürür.
        """
        clean_alert = (alert_description or "").strip()
        is_general_scan = len(clean_alert) == 0

        allowed_str = ", ".join(ALLOWED_EVENT_TYPES)

        if is_general_scan:
            verification_prompt = (
                "Inspect this traffic surveillance camera image carefully. "
                "Check step-by-step for any abnormal traffic event: "
                "(1) a vehicle stopped or parked on the emergency shoulder / roadside outside the active lanes, "
                "(2) a vehicle accident or collision, "
                "(3) fire or smoke, "
                "(4) debris or cargo spilled on the road, "
                "(5) heavy traffic congestion. "
                "If all vehicles are driving normally within their lanes with no incident, classify as normal_traffic.\n"
                "Respond ONLY with a valid JSON object:\n"
                "{\n"
                '  "explanation": "First state whether any vehicle is stopped on the shoulder or if any accident, smoke, debris, or jam is visible; otherwise state traffic is normal",\n'
                f'  "event_type": "choose strictly ONE of: {allowed_str}",\n'
                '  "confirmed": true if an abnormal traffic event is present, or false if normal_traffic,\n'
                '  "confidence": "high, medium, or low"\n'
                "}"
            )
        else:
            if clean_alert.lower().startswith("it has been reported"):
                mits_question = (
                    clean_alert if clean_alert.endswith("?") else f"{clean_alert.rstrip('.')}?"
                )
            else:
                clause = clean_alert.rstrip(".?")
                if clause and clause[0].isupper() and not clause[:2].isupper():
                    clause = clause[0].lower() + clause[1:]
                mits_question = f"It has been reported that {clause}. Is that correct?"

            verification_prompt = (
                f"{mits_question}\n"
                "Verify carefully against the traffic camera image and respond ONLY with a valid JSON object:\n"
                "{\n"
                '  "explanation": "Start with Yes or No, then briefly describe what is actually visible in the image",\n'
                '  "confirmed": true or false,\n'
                f'  "event_type": "choose strictly ONE of: {allowed_str}",\n'
                '  "confidence": "high, medium, or low"\n'
                "}"
            )

        infer_res = self.inference_image(
            query=verification_prompt,
            image=image,
            max_width=max_width,
            max_height=max_height,
            bgr_to_rgb=bgr_to_rgb,
            max_new_tokens=max_new_tokens,
            clear_cuda_cache=clear_cuda_cache,
        )

        parsed, fallback_used = _parse_verification_output(
            raw_text=infer_res["response"],
            alert_description=clean_alert,
            is_general_scan=is_general_scan,
        )
        parsed["elapsed_sec"] = infer_res["elapsed_sec"]
        parsed["elapsed_ms"] = infer_res["elapsed_ms"]
        parsed["fallback_used"] = fallback_used
        parsed["raw_response"] = infer_res["response"]
        return parsed


def _is_box_4tuple(candidate: Any) -> bool:
    if not isinstance(candidate, (list, tuple)) or len(candidate) != 4:
        return False
    return all(
        isinstance(v, (int, float)) and not isinstance(v, bool) for v in candidate
    )


def _extract_bboxes_from_text(
    raw_text: str,
) -> Tuple[list[Tuple[str, Tuple[float, float, float, float]]], str]:
    """
    Model çıktısındaki bounding box koordinatlarını ayıklar.
    Desteklenen formatlar:
      1) MITS Python/JSON sözlüğü: {'car': [[x1, y1, x2, y2], ...], 'truck': [...]}
      2) Qwen2.5-VL JSON dizisi: [{"bbox_2d": [x1, y1, x2, y2], "label": "car"}, ...]
      3) Qwen <box> etiketleri: <ref>car</ref><box>(x1,y1),(x2,y2)</box>
    Dönüş: ([(etiket, (xmin, ymin, xmax, ymax)), ...], kaynak_ipucu)
    """
    results: list[Tuple[str, Tuple[float, float, float, float]]] = []

    # 1. Qwen <box> etiket formatı kontrolü
    tag_pattern = re.compile(
        r"(?:<ref>(.*?)</ref>\s*)?(?:<box>|<\|box_start\|>)\s*"
        r"[(\[]?\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*[)\]]?\s*,\s*"
        r"[(\[]?\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*[)\]]?\s*"
        r"(?:</box>|<\|box_end\|>)",
        flags=re.DOTALL,
    )
    for match in tag_pattern.finditer(raw_text):
        label = (match.group(1) or "object").strip()
        coords = (
            float(match.group(2)),
            float(match.group(3)),
            float(match.group(4)),
            float(match.group(5)),
        )
        results.append((label, coords))
    if results:
        return results, "qwen_box_tag"

    cleaned = _strip_markdown_fences(raw_text)

    # 2. JSON dizisi veya Python/JSON sözlüğünü ayrıştırma
    candidates: list[str] = [cleaned]
    bracket_pairs = [("[", "]"), ("{", "}")]
    for open_ch, close_ch in bracket_pairs:
        s_idx = cleaned.find(open_ch)
        e_idx = cleaned.rfind(close_ch) + 1
        if s_idx != -1 and e_idx > s_idx:
            candidates.append(cleaned[s_idx:e_idx])

    parsed_obj: Any = None
    for snippet in candidates:
        for parser in (json.loads, ast.literal_eval):
            try:
                parsed_obj = parser(snippet)
                break
            except Exception:
                continue
        if parsed_obj is not None:
            break

    if isinstance(parsed_obj, dict):
        # Tekil Qwen2.5-VL nesnesi: {"bbox_2d": [...], "label": "..."}
        for box_key in ("bbox_2d", "bbox", "box", "coordinates"):
            if box_key in parsed_obj and _is_box_4tuple(parsed_obj[box_key]):
                lbl = str(
                    parsed_obj.get("label")
                    or parsed_obj.get("category")
                    or parsed_obj.get("class")
                    or "object"
                )
                b = parsed_obj[box_key]
                hint = "bbox_2d_json" if box_key == "bbox_2d" else "dict"
                return [(lbl, (float(b[0]), float(b[1]), float(b[2]), float(b[3])))], hint

        # Etiket -> kutu listesi sözlüğü: {'truck': [[...], [...]], 'car': [[...]]}
        for label, boxes in parsed_obj.items():
            if _is_box_4tuple(boxes):
                results.append(
                    (str(label), (float(boxes[0]), float(boxes[1]), float(boxes[2]), float(boxes[3])))
                )
            elif isinstance(boxes, (list, tuple)):
                for item in boxes:
                    if _is_box_4tuple(item):
                        results.append(
                            (str(label), (float(item[0]), float(item[1]), float(item[2]), float(item[3])))
                        )
        return results, "dict"

    if isinstance(parsed_obj, list):
        if _is_box_4tuple(parsed_obj):
            b = parsed_obj
            return [("object", (float(b[0]), float(b[1]), float(b[2]), float(b[3])))], "list"

        hint = "list"
        for item in parsed_obj:
            if _is_box_4tuple(item):
                results.append(
                    ("object", (float(item[0]), float(item[1]), float(item[2]), float(item[3])))
                )
            elif isinstance(item, dict):
                for box_key in ("bbox_2d", "bbox", "box", "coordinates"):
                    if box_key in item and _is_box_4tuple(item[box_key]):
                        if box_key == "bbox_2d":
                            hint = "bbox_2d_json"
                        lbl = str(
                            item.get("label")
                            or item.get("category")
                            or item.get("class")
                            or "object"
                        )
                        b = item[box_key]
                        results.append(
                            (lbl, (float(b[0]), float(b[1]), float(b[2]), float(b[3])))
                        )
                        break
        return results, hint

    return results, "unknown"


def _detect_coordinate_scale(
    boxes: Sequence[Tuple[str, Tuple[float, float, float, float]]],
    img_width: int,
    img_height: int,
    inference_size: Optional[Tuple[int, int]] = None,
    source_hint: str = "unknown",
) -> Tuple[str, Tuple[int, int]]:
    """
    Koordinat ölçeğini otomatik tespit eder:
      - 'normalized': [0, 1] aralığı
      - 'scale_1000': [0, 1000] aralığı
      - 'pixel': Doğrudan piksel koordinatları (referans boyutuyla birlikte)
    """
    all_vals = [v for _, box in boxes for v in box]
    min_val = min(all_vals)
    max_x = max(max(box[0], box[2]) for _, box in boxes)
    max_y = max(max(box[1], box[3]) for _, box in boxes)
    max_val = max(max_x, max_y)

    ref_w, ref_h = inference_size if inference_size is not None else (img_width, img_height)

    # 1. [0, 1] normalize koordinatlar
    if max_val <= 1.05 and min_val >= -0.05:
        return "normalized", (img_width, img_height)

    # 2. Qwen <box> etiketleri standart olarak [0, 1000] ölçeğindedir
    if source_hint == "qwen_box_tag" and max_val <= 1005.0:
        return "scale_1000", (1000, 1000)

    # 3. 1000 sınırını aşan değerler kesinlikle piksel koordinatıdır
    if max_val > 1005.0:
        if max_x <= ref_w * 1.02 and max_y <= ref_h * 1.02:
            return "pixel", (ref_w, ref_h)
        return "pixel", (img_width, img_height)

    # 4. Referans piksel boyutlarını aşıp 1000 içinde kalan değerler [0, 1000] ölçeklidir
    if (max_x > ref_w * 1.01 or max_y > ref_h * 1.01) and max_val <= 1005.0:
        return "scale_1000", (1000, 1000)

    # 5. Tam 1000 sınırına oturan koordinatlar (görüntü boyutu 1000 değilken
    if (
        source_hint != "bbox_2d_json"
        and (abs(max_x - 1000.0) < 1e-3 or abs(max_y - 1000.0) < 1e-3)
        and ref_w != 1000
        and ref_h != 1000
    ):
        return "scale_1000", (1000, 1000)

    # 6. Görüntü piksel sınırları içindeki koordinatlar doğrudan piksel kabul edilir
    return "pixel", (ref_w, ref_h)


def draw_normalized_bboxes(
    image_path: ImageInput,
    model_output: Union[str, dict[str, Any]],
    save_path: Union[str, Path] = "output_result.jpg",
    *,
    inference_size: Optional[Tuple[int, int]] = None,
    coord_scale: str = "auto",
    bgr_to_rgb: bool = True,
) -> int:
    """
    Model çıktısındaki [0, 1] normalize, [0, 1000] ölçekli veya doğrudan piksel
    cinsinden koordinatları otomatik tespit edip görsel üzerine doğru ölçekle çizer.
    """
    if isinstance(model_output, dict):
        raw_text = str(model_output.get("response", ""))
        if inference_size is None and isinstance(model_output.get("inference_size"), tuple):
            inference_size = model_output["inference_size"]
    else:
        raw_text = str(model_output)

    extracted_boxes, source_hint = _extract_bboxes_from_text(raw_text)
    if not extracted_boxes:
        print("Çıktıda çizilecek geçerli koordinat bulunamadı.")
        return 0

    image = load_pil_image(image_path, bgr_to_rgb=bgr_to_rgb)
    width, height = image.size

    if coord_scale == "auto":
        detected_scale, (ref_w, ref_h) = _detect_coordinate_scale(
            extracted_boxes,
            img_width=width,
            img_height=height,
            inference_size=inference_size,
            source_hint=source_hint,
        )
    else:
        detected_scale = coord_scale
        ref_w, ref_h = (
            inference_size if inference_size is not None else (width, height)
        )

    scale_labels = {
        "normalized": "[0, 1] normalize",
        "scale_1000": "[0, 1000] ölçekli",
        "pixel": f"doğrudan piksel (referans: {ref_w}x{ref_h})",
    }
    print(f"Tespit edilen koordinat ölçeği: {scale_labels.get(detected_scale, detected_scale)}")

    draw = ImageDraw.Draw(image)
    box_count = 0

    for label, (xmin, ymin, xmax, ymax) in extracted_boxes:
        if detected_scale == "normalized":
            fx1 = xmin * width
            fy1 = ymin * height
            fx2 = xmax * width
            fy2 = ymax * height
        elif detected_scale == "scale_1000":
            fx1 = (xmin / 1000.0) * width
            fy1 = (ymin / 1000.0) * height
            fx2 = (xmax / 1000.0) * width
            fy2 = (ymax / 1000.0) * height
        elif detected_scale == "pixel":
            scale_x = width / float(ref_w) if ref_w > 0 else 1.0
            scale_y = height / float(ref_h) if ref_h > 0 else 1.0
            fx1 = xmin * scale_x
            fy1 = ymin * scale_y
            fx2 = xmax * scale_x
            fy2 = ymax * scale_y
        else:
            raise ValueError(f"Geçersiz coord_scale değeri: {detected_scale}")

        x1, x2 = sorted((int(round(fx1)), int(round(fx2))))
        y1, y2 = sorted((int(round(fy1)), int(round(fy2))))

        x1 = max(0, min(width - 1, x1))
        y1 = max(0, min(height - 1, y1))
        x2 = max(0, min(width, x2))
        y2 = max(0, min(height, y2))

        if x2 <= x1 or y2 <= y1:
            continue

        draw.rectangle([x1, y1, x2, y2], outline="red", width=3)
        draw.text((x1, max(0, y1 - 14)), label, fill="red")
        box_count += 1

    output_file = Path(save_path)
    output_file.parent.mkdir(parents=True, exist_ok=True)
    image.save(output_file)
    print(f"{box_count} kutu çizildi -> {output_file.resolve()}")
    return box_count


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Qwen2.5-VL-3B-Instruct-Traffic ile trafik kamera görüntüsü analizi"
    )
    parser.add_argument(
        "--model",
        type=str,
        default=str(DEFAULT_RELATIVE_MODEL_PATH),
        help="Model klasör yolu (proje köküne göreli veya mutlak yol).",
    )
    parser.add_argument(
        "--image_path",
        type=str,
        default=str(DEFAULT_TEST_IMAGE),
        help="Analiz edilecek görselin dosya yolu.",
    )
    parser.add_argument(
        "--mode",
        type=str,
        choices=["qa", "verify", "localize"],
        default="qa",
        help="Çalışma modu: 'qa' (soru-cevap), 'verify' (ihbar doğrulama), 'localize' (konum çizimi).",
    )
    parser.add_argument(
        "--question",
        type=str,
        default=None,
        help="Modele yöneltilecek soru (qa), doğrulanacak ihbar metni (verify) veya konumlandırma komutu (localize).",
    )
    parser.add_argument(
        "--output_path",
        type=str,
        default="output_result.jpg",
        help="'localize' modunda kutuların çizileceği çıktı görsel yolu.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda:0",
        help="Modelin yükleneceği cihaz (varsayılan: cuda:0).",
    )
    parser.add_argument(
        "--no_4bit",
        action="store_true",
        help="4-bit NF4 kuantizasyonu devre dışı bırakıp bfloat16 ile yükler.",
    )
    return parser


def main() -> None:
    parser = build_arg_parser()
    args = parser.parse_args()

    resolved_model = resolve_model_path(args.model)
    resolved_image = resolve_image_path(args.image_path)

    default_prompts = {
        "qa": "Describe the traffic condition and any abnormal situation visible in this scene.",
        "verify": "There is a vehicle stopped on the left side of the road.",
        "localize": "localize all vehicles, output bounding bboxes.",
    }
    prompt_text: str = (
        args.question if args.question is not None else default_prompts[args.mode]
    )

    print(f"Model yükleniyor: {resolved_model}")
    print(f"Görsel: {resolved_image}")
    print(f"Mod: {args.mode} | 4-bit: {not args.no_4bit}")

    vlm = Qwen2_5VL(
        model_name=resolved_model,
        device_map=args.device,
        use_4bit=not args.no_4bit,
    )

    if args.mode == "qa":
        result = vlm.inference_image(query=prompt_text, image=resolved_image)
        print(f"\n[QA Yanıtı] ({result['elapsed_sec']:.3f} sn / {result['elapsed_ms']:.1f} ms):")
        print(result["response"])

    elif args.mode == "verify":
        verification = vlm.verify_event(
            image=resolved_image,
            alert_description=prompt_text,
        )
        output_json = {
            "confirmed": verification["confirmed"],
            "event_type": verification["event_type"],
            "confidence": verification["confidence"],
            "explanation": verification["explanation"],
            "elapsed_sec": verification["elapsed_sec"],
            "elapsed_ms": verification["elapsed_ms"],
        }
        print(
            f"\n[İhbar Doğrulama Sonucu] "
            f"({verification['elapsed_sec']:.3f} sn / {verification['elapsed_ms']:.1f} ms | "
            f"Fallback: {verification['fallback_used']}):"
        )
        print(json.dumps(output_json, ensure_ascii=False, indent=2))

    elif args.mode == "localize":
        result = vlm.inference_image(query=prompt_text, image=resolved_image)
        print(f"\n[Localize Çıktısı] ({result['elapsed_sec']:.3f} sn / {result['elapsed_ms']:.1f} ms):")
        print(result["response"])
        draw_normalized_bboxes(
            resolved_image,
            result,
            save_path=args.output_path,
        )


if __name__ == "__main__":
    main()
