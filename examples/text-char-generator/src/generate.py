import torch


def generate_text(model, chars, stoi, prompt, length=300, temperature=0.8, top_k=8, seed=42):
    if not prompt:
        raise ValueError("Введите начало текста")
    if len(prompt) > 200:
        raise ValueError("Начало текста должно быть не длиннее 200 символов")
    if not 1 <= length <= 500:
        raise ValueError("Длина продолжения должна быть от 1 до 500")
    if temperature <= 0:
        raise ValueError("Temperature должна быть больше нуля")
    if top_k < 1:
        raise ValueError("top_k должен быть не меньше 1")
    unknown = sorted(set(prompt) - set(chars))
    if unknown:
        raise ValueError(f"Незнакомые символы: {unknown}")

    device = next(model.parameters()).device
    random_source = torch.Generator(device=device).manual_seed(int(seed))
    x = torch.tensor([[stoi[char] for char in prompt]], device=device)
    model.eval()
    result = list(prompt)
    hidden = None

    with torch.inference_mode():
        logits, hidden = model(x, hidden)
        for _ in range(length):
            next_logits = logits[:, -1, :] / temperature
            values, indices = next_logits.topk(min(top_k, len(chars)))
            filtered = torch.full_like(next_logits, float("-inf"))
            filtered.scatter_(1, indices, values)
            next_id = torch.multinomial(filtered.softmax(-1), 1, generator=random_source)
            result.append(chars[next_id.item()])
            logits, hidden = model(next_id, hidden)

    return "".join(result)
