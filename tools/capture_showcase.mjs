import { spawnSync } from "node:child_process";
import { mkdir, mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { chromium } from "../frontend/node_modules/playwright-core/index.mjs";

const root = resolve(dirname(fileURLToPath(import.meta.url)), "..");
const outputDir = join(root, "docs", "media");
const scratchDir = await mkdtemp(join(tmpdir(), "motionforge-showcase-"));
const chromePath = process.env.CHROME_PATH ?? "C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe";
const ffmpegPath = process.env.FFMPEG_PATH ?? "ffmpeg";
const api = "http://127.0.0.1:8010";

function runFfmpeg(args) {
  const result = spawnSync(ffmpegPath, args, { encoding: "utf8", windowsHide: true });
  if (result.status !== 0) {
    throw new Error(`ffmpeg failed: ${result.stderr || result.error?.message || result.status}`);
  }
}

async function clickHistoryItem(page, prompt) {
  const prompts = await page.locator("button.history-item").evaluateAll((buttons) =>
    buttons.map((button) => button.getAttribute("title")),
  );
  const index = prompts.findIndex((value) => value === prompt);
  if (index < 0) throw new Error(`History item not found: ${prompt}`);
  await page.locator("button.history-item").nth(index).click();
  await page.waitForFunction((itemIndex) =>
    document.querySelectorAll("button.history-item")[itemIndex]?.getAttribute("aria-pressed") === "true",
    index,
  );
  await page.waitForTimeout(350);
}

async function setFrame(page, frame) {
  const seek = page.locator('input[aria-label="Seek frame"]');
  await seek.evaluate((input, value) => {
    Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, "value").set.call(input, String(value));
    input.dispatchEvent(new Event("input", { bubbles: true }));
  }, frame);
  await page.waitForFunction((expectedFrame) =>
    document.querySelector(".frameno")?.textContent?.startsWith(`Frame ${expectedFrame} /`),
    frame,
  );
  await page.waitForTimeout(50);
}

async function captureViewportGif(page, name, frames, fps, width) {
  const frameDir = join(scratchDir, name);
  await mkdir(frameDir, { recursive: true });
  const viewport = page.locator(".viewport");
  const playButton = page.locator(".transport-tools .play");
  if ((await playButton.getAttribute("title"))?.startsWith("Pause")) await playButton.click();
  const maxFrame = Number(await page.locator('input[aria-label="Seek frame"]').getAttribute("max"));
  if (!Number.isInteger(maxFrame) || maxFrame < 1) throw new Error(`Could not read the frame range for ${name}.`);

  for (let frame = 0; frame < frames; frame += 1) {
    const targetFrame = Math.round(frame * maxFrame / (frames - 1));
    await setFrame(page, targetFrame);
    await viewport.screenshot({ path: join(frameDir, `frame-${String(frame).padStart(3, "0")}.png`) });
  }

  const output = join(outputDir, `${name}.gif`);
  runFfmpeg([
    "-y", "-framerate", String(fps), "-i", join(frameDir, "frame-%03d.png"),
    "-filter_complex",
    `[0:v]scale=${width}:-1:flags=lanczos,split[video][palette_source];[palette_source]palettegen=stats_mode=diff[palette];[video][palette]paletteuse=dither=bayer:bayer_scale=4`,
    "-loop", "0", "-gifflags", "+transdiff", output,
  ]);
  return output;
}

await mkdir(outputDir, { recursive: true });
const projectResponse = await fetch(`${api}/api/projects`).then((response) => {
  if (!response.ok) throw new Error(`Could not load local projects (${response.status})`);
  return response.json();
});
const project = projectResponse.projects.find((item) => item.name === "MotionForge Showcase");
if (!project) throw new Error('Create a project named "MotionForge Showcase" and populate it with the sample animations first.');
const { animations } = await fetch(`${api}/api/projects/${project.id}/animations`).then((response) => {
  if (!response.ok) throw new Error(`Could not load showcase history (${response.status})`);
  return response.json();
});
const walk = animations.find((item) => item.prompt === "Normal Walk");
const fridge = animations.find((item) => item.timeline?.interaction === "fridge");
const cutscene = animations.find((item) => item.timeline?.segments?.length === 8);
if (!walk || !fridge || !cutscene) {
  throw new Error("Showcase project must contain Normal Walk, a fridge interaction, and an eight-step cutscene.");
}

const browser = await chromium.launch({
  executablePath: chromePath,
  headless: true,
  args: ["--enable-webgl", "--ignore-gpu-blocklist", "--enable-unsafe-swiftshader"],
});

try {
  const page = await browser.newPage({ viewport: { width: 1680, height: 1050 }, deviceScaleFactor: 1 });
  page.on("pageerror", (error) => console.error(`Browser error: ${error.message}`));
  await page.goto("http://127.0.0.1:5173/#/studio", { waitUntil: "domcontentloaded" });
  await page.locator("button.project-select").first().waitFor();

  const projects = await page.locator("button.project-select").evaluateAll((buttons) =>
    buttons.map((button) => button.getAttribute("title")),
  );
  const projectIndex = projects.indexOf("Open MotionForge Showcase");
  if (projectIndex < 0) throw new Error("MotionForge Showcase project is missing from the editor.");
  await page.locator("button.project-select").nth(projectIndex).click();
  await page.locator("button.history-item").first().waitFor();
  await page.waitForTimeout(500);

  console.log("Capturing the eight-action cutscene editor...");
  await clickHistoryItem(page, cutscene.prompt);
  await page.waitForFunction(() => document.querySelectorAll(".segment").length === 8);
  await page.locator('.transport-tools button[title^="Pause"]').click();
  await page.locator('.transport-tools button[title="First frame"]').click();
  await page.screenshot({ path: join(outputDir, "cutscene-editor.png"), fullPage: true });

  console.log("Capturing the player walk cycle...");
  await clickHistoryItem(page, walk.prompt);
  await captureViewportGif(page, "player-walk", 36, 12, 820);

  console.log("Capturing the refrigerator interaction...");
  await clickHistoryItem(page, fridge.prompt);
  await captureViewportGif(page, "fridge-interaction", 64, 8, 820);
  await setFrame(page, 185);
  await page.screenshot({ path: join(outputDir, "fridge-editor.png"), fullPage: true });

  console.log(`Captured showcase media in ${outputDir}`);
} finally {
  await browser.close();
  await rm(scratchDir, { recursive: true, force: true });
}
