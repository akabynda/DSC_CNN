"use strict";

// Optional end-to-end checks for behavior the Node-only DOM fixture cannot exercise.
const assert = require("node:assert/strict");
const fs = require("node:fs/promises");
const path = require("node:path");
const { pathToFileURL } = require("node:url");
const { chromium } = require("playwright");

const entry = pathToFileURL(path.resolve(__dirname, "../index.html"));
const root = new URL(".", entry).href;

async function checkPage(page, mobile) {
  const errors = [];
  page.on("pageerror", error => errors.push(error.message));
  page.on("requestfailed", request => errors.push(request.url()));
  page.on("request", request => {
    const url = request.url();
    if (!url.startsWith(root) && !url.startsWith("blob:")) errors.push(url);
  });
  const nav = section => page.locator('[data-nav="' + section + '"]').click();
  const figure = async number => {
    await page.fill("#number", String(number));
    await page.press("#number", "Enter");
    await page.locator("#imageA").evaluate(image => image.decode());
  };

  await page.goto(entry.href);
  await page.locator("#ready").waitFor({ timeout: 45000 });
  assert.equal(await page.evaluate(() => navigator.onLine), false);
  await nav("figure");
  await figure(9);
  // A hollow reference square must receive a hit at its center, not just on its stroke.
  const square = page.locator('#svgA [data-event="0"] rect[width="10"]').first();
  await square.scrollIntoViewIfNeeded();
  const box = await square.boundingBox();
  const x = box.x + box.width / 2, y = box.y + box.height / 2;
  if (mobile) await page.touchscreen.tap(x, y);
  else await page.mouse.click(x, y);
  assert.equal(await page.inputValue("#zoom"), "e0");

  await page.selectOption("#subset", "different");
  await nav("rules");
  assert.match(await page.textContent("#group option:checked"), /Group 2 .*different/);
  await page.selectOption("#groupQ", "45");
  assert.match(await page.textContent("#groupNote"), /Figure 9 .*No responses compete/);

  await nav("figure");
  await figure(488);
  await page.uncheck("#overlay");
  await page.uncheck("#hidden");
  await nav("rules");
  await page.selectOption("#groupQ", "40");
  await page.selectOption("#radius", "8");
  await page.selectOption("#group", "0");
  await page.click("#applyRules");
  assert(await page.isChecked("#overlay") && await page.isChecked("#hidden"));
  assert(await page.isVisible("#svgA") && await page.isVisible("#svgB"));
  assert.notEqual(await page.innerHTML("#svgA"), await page.innerHTML("#svgB"));

  await nav("overview");
  const preset = page.locator('[data-preset="width"]');
  await page.locator("details").filter({ has: preset }).locator("summary").first().click();
  await preset.click();
  const delta = page.locator("#stats .delta").first();
  assert.equal(await delta.textContent(), "−0.0000051");
  await page.click("#swap");
  assert.equal(await delta.textContent(), "+0.0000051");

  const [download] = await Promise.all([
    page.waitForEvent("download"),
    page.click('[data-download="scores"]'),
  ]);
  const csv = await fs.readFile(await download.path(), "utf8");
  const [header, ...rows] = csv.trimEnd().split(/\r?\n/);
  const fields = header.split(",");
  for (const key of ["matched", "visible", "extra", "center_f1"]) assert(fields.includes(key), key);
  assert.equal(rows.length, await page.locator("#sideA option").count());
  for (const row of rows) {
    const values = row.split(",");
    const number = name => Number(values[fields.indexOf(name)]);
    const hits = number("matched");
    assert(Number.isFinite(number("center_f1")));
    assert.equal(number("center_f1"), 2 * hits / (number("visible") + hits + number("extra")));
  }
  assert.deepEqual(errors, []);
}

async function main() {
  const browser = await chromium.launch({ channel: "chrome", headless: true });
  try {
    for (const width of [1440, 375]) {
      const mobile = width === 375;
      const page = await browser.newPage({
        viewport: { width, height: 900 }, isMobile: mobile, hasTouch: mobile, offline: true,
      });
      await checkPage(page, mobile);
      await page.close();
      console.log("Offline file: smoke check passed at " + width + " px");
    }
  } finally {
    await browser.close();
  }
}

main().catch(error => { console.error(error); process.exitCode = 1; });
