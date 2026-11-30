# Custom Negative Presets (`negatives/`)

GO-SD dynamically loads all `.json` and `.ini` files in this folder (sorted alphabetically by filename). Add or edit files anytime **without restarting the server**—refresh your browser to see updated negative presets immediately.

## Option 1: JSON Format (`.json`)

Single object or array of objects:

```json
{
  "id": "portrait_cleanup",
  "name": "Portrait Eye & Teeth Fixer",
  "negative_prompt": "cross-eyed, asymmetric eyes, bad teeth, deformed lips, plastic skin, blurry"
}
```

## Option 2: INI Format (`.ini`)

```ini
[architecture_clean]
name = Clean Architectural Lines
negative_prompt = warped perspective, bent walls, tilted horizon, people, cars, power lines, blurry
```
