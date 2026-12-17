import {chromium} from "playwright-core";
import assert from "node:assert/strict";
const browser=await chromium.launch({channel:"chrome",headless:true});
const page=await browser.newPage();
try {
  await page.route("http://127.0.0.1:8010/**",route=>route.continue({url:route.request().url().replace(":8010/",":18010/")}));
  await page.goto("http://127.0.0.1:5173/#/training");
  const second=process.env.GEN2_TRAIN_CHECK==="1";
  await page.getByText(second?"24 clips":"2 clips",{exact:true}).waitFor({timeout:10000});
  const response=page.waitForResponse(r=>r.url().includes("/training/model/train"));
  if(second) await page.getByRole("button",{name:"Train Gen 2"}).click();
  else await page.locator(".training-start").click();
  assert.ok((await response).ok());
  if(second) await page.locator(".chip").getByText("Model ready").or(page.getByText("Model ready",{exact:true})).first().waitFor({timeout:100000});
  else await page.getByText(/Local model trained on 2 motion/).waitFor({timeout:12000});
  console.log("Isolated training finished",await page.locator(".chip").innerText());
} finally {await browser.close()}

