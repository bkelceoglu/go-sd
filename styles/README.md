# Custom Style Presets (`styles/`)

GO-SD loads all `.json` and `.ini` files inside this folder dynamically (sorted alphabetically by filename). You can edit existing files or add new ones **without restarting the server**—refresh the browser to see your new styles immediately.

## Option 1: JSON Format (`.json`)

A `.json` file can contain either a **single preset object** or an **array of presets**:

```json
{
  "id": "watercolor_sketch",
  "name": "Loose Architectural Watercolor",
  "positive_suffix": "loose architectural watercolor sketch, fountain pen ink lines, cold press paper texture",
  "negative_prompt": "3d render, photorealistic, blurry, watermark, text"
}
```

## Option 2: INI Format (`.ini`)

You can also create `.ini` files where each `[section]` defines a preset ID:

```ini
[anime_cel]
name = Classic 90s Cel-Shaded Anime
positive_suffix = retro 1990s anime cel shading, hand-painted background, film grain, crisp lineart
negative_prompt = 3d cgi, photorealistic, modern smooth shading, watermark

[noir_comic]
name = High-Contrast Graphic Novel Ink
positive_suffix = stark black and white graphic novel ink illustration, dramatic chiaroscuro shadows
negative_prompt = pastel colors, blurry, soft lighting, photo
```
