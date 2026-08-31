#include "BehaviorInfer.h"
#include "Ov7725.h"
#include "ST7735.h"
#include "ST7735_Image.h"
#include "eye.h"
#include "eye_data.h"
#include "stm32h7xx_hal.h"
#include <math.h>

/* The generated symbols follow the "model name" field in CubeMX's X-CUBE-AI
   pane, which is currently "eye".  Rename the model there and every ai_eye_*
   below becomes ai_<newname>_*. */

static AI_ALIGNED(32) ai_u8 s_activations[AI_EYE_DATA_ACTIVATIONS_SIZE];
static ai_handle s_network = AI_HANDLE_NULL;
static uint8_t s_ready;

/* Kept so the LCD can show exactly what the model saw.  The AI input tensor
   itself lives inside the activation buffer and is overwritten during the
   forward pass, so it cannot be read back after ai_eye_run(). */
static uint8_t s_input_u8[BEHAVIOR_IN_W * BEHAVIOR_IN_H];

static const char *const s_labels[BEHAVIOR_N_CLASSES] = {
  "SAFE", "TALKING", "TEXTING", "TURNING"
};

const char *BehaviorInfer_Label(uint8_t cls)
{
  return (cls < BEHAVIOR_N_CLASSES) ? s_labels[cls] : "?";
}

static uint8_t rgb565_to_gray(uint8_t b0, uint8_t b1)
{
  uint16_t pix = ((uint16_t)b0 << 8) | (uint16_t)b1;
  uint8_t r5 = (uint8_t)(pix >> 11);
  uint8_t g6 = (uint8_t)((pix >> 5) & 0x3FU);
  uint8_t b5 = (uint8_t)(pix & 0x1FU);
  uint8_t r8 = (uint8_t)((r5 << 3) | (r5 >> 2));
  uint8_t g8 = (uint8_t)((g6 << 2) | (g6 >> 4));
  uint8_t b8 = (uint8_t)((b5 << 3) | (b5 >> 2));
  /* ITU-R 601 luma, the same weighting PIL's "L" conversion uses in training. */
  return (uint8_t)(((uint16_t)77U * r8 + (uint16_t)150U * g8 + (uint16_t)29U * b8) >> 8);
}

/* Whole frame -> 64x64, box average.
 *
 * Training resized the entire 640x480 image to 64x64 - it did NOT crop.  The
 * old EyeInfer took a fixed 64x64 window instead, which is why a model with a
 * good validation score can read as noise on target.  The source boxes tile
 * exactly, so every source pixel is read once. */
static void downscale_frame(const uint8_t *frame, uint8_t *dst)
{
  uint32_t src_w = OV7725_GetWidth();
  uint32_t src_h = OV7725_GetHeight();
  uint32_t dx, dy;

  for (dy = 0U; dy < BEHAVIOR_IN_H; dy++)
  {
    uint32_t y0 = (dy * src_h) / BEHAVIOR_IN_H;
    uint32_t y1 = (((dy + 1U) * src_h) + BEHAVIOR_IN_H - 1U) / BEHAVIOR_IN_H;
    if (y1 <= y0) { y1 = y0 + 1U; }
    if (y1 > src_h) { y1 = src_h; }

    for (dx = 0U; dx < BEHAVIOR_IN_W; dx++)
    {
      uint32_t x0 = (dx * src_w) / BEHAVIOR_IN_W;
      uint32_t x1 = (((dx + 1U) * src_w) + BEHAVIOR_IN_W - 1U) / BEHAVIOR_IN_W;
      uint32_t sum = 0U;
      uint32_t n = 0U;
      uint32_t sx, sy;

      if (x1 <= x0) { x1 = x0 + 1U; }
      if (x1 > src_w) { x1 = src_w; }

      for (sy = y0; sy < y1; sy++)
      {
        const uint8_t *row = &frame[(sy * src_w) * 2U];
        for (sx = x0; sx < x1; sx++)
        {
          sum += rgb565_to_gray(row[sx * 2U], row[sx * 2U + 1U]);
          n++;
        }
      }

#if BEHAVIOR_MIRROR_X
      dst[dy * BEHAVIOR_IN_W + (BEHAVIOR_IN_W - 1U - dx)] = (uint8_t)(sum / n);
#else
      dst[dy * BEHAVIOR_IN_W + dx] = (uint8_t)(sum / n);
#endif
    }
  }
}

/* Per-image contrast standardisation, byte-for-byte what prepare_behavior.py did:
 *
 *   v = clip(round(128 + (g - mean) * 255 / (6 * max(std, 1))), 0, 255)
 *
 * At 64x64 a driver in dark clothing against a dark seat has almost no pose
 * contrast, and pose is the whole signal here.  The std floor means a covered
 * lens maps to flat 128 rather than amplified sensor noise. */
static void standardize(uint8_t *buf)
{
  const uint32_t n = BEHAVIOR_IN_W * BEHAVIOR_IN_H;
  uint32_t sum = 0U;
  uint32_t sumsq = 0U;
  uint32_t i;
  float mean, var, sd, scale;

  for (i = 0U; i < n; i++)
  {
    uint32_t g = buf[i];
    sum += g;
    sumsq += g * g;
  }

  mean = (float)sum / (float)n;
  var = ((float)sumsq / (float)n) - (mean * mean);
  sd = (var > 0.0f) ? sqrtf(var) : 0.0f;
  if (sd < 1.0f) { sd = 1.0f; }
  scale = 255.0f / (6.0f * sd);

  for (i = 0U; i < n; i++)
  {
    float v = 128.0f + (((float)buf[i]) - mean) * scale;
    int32_t iv = (int32_t)(v + 0.5f);
    if (iv < 0) { iv = 0; }
    if (iv > 255) { iv = 255; }
    buf[i] = (uint8_t)iv;
  }
}

bool BehaviorInfer_Init(void)
{
  ai_error err;
  const ai_handle acts[1] = { s_activations };

  s_ready = 0U;
  s_network = AI_HANDLE_NULL;

  err = ai_eye_create_and_init(&s_network, acts, NULL);
  if (err.type != AI_ERROR_NONE)
  {
    return false;
  }

  s_ready = 1U;
  return true;
}

bool BehaviorInfer_Run(const uint8_t *frame, BehaviorResult *res)
{
  ai_buffer *in;
  ai_buffer *out;
  ai_i8 *dst;
  const ai_i8 *q;
  ai_i32 n;
  uint32_t t0, i;
  uint8_t best;

  if ((s_ready == 0U) || (frame == NULL) || (res == NULL))
  {
    return false;
  }

  in = ai_eye_inputs_get(s_network, NULL);
  if ((in == NULL) || (in->data == NULL))
  {
    return false;
  }

  downscale_frame(frame, s_input_u8);
  standardize(s_input_u8);

  /* Input quantization is QLinear(1.0, -128), so the int8 tensor is simply
     v - 128.  Confirmed in eye_generate_report.txt; if a future conversion
     reports a scale other than 1.0 this line must change with it. */
  dst = (ai_i8 *)in->data;
  for (i = 0U; i < (BEHAVIOR_IN_W * BEHAVIOR_IN_H); i++)
  {
    dst[i] = (ai_i8)((int16_t)s_input_u8[i] - 128);
  }

  out = ai_eye_outputs_get(s_network, NULL);

  t0 = HAL_GetTick();
  n = ai_eye_run(s_network, in, out);
  res->ms = HAL_GetTick() - t0;

  if (n <= 0)
  {
    return false;
  }

  out = ai_eye_outputs_get(s_network, NULL);
  if ((out == NULL) || (out->data == NULL))
  {
    return false;
  }

  /* Output QLinear(0.00390625, -128): prob = (q + 128) / 256. */
  q = (const ai_i8 *)out->data;
  best = 0U;
  for (i = 0U; i < BEHAVIOR_N_CLASSES; i++)
  {
    uint32_t p = (uint32_t)((int16_t)q[i] + 128);
    res->prob[i] = (uint8_t)((p * 100U + 128U) / 256U);
    if (q[i] > q[best])
    {
      best = (uint8_t)i;
    }
  }

  res->top = best;
  res->confidence = res->prob[best];
  res->safe_pct = res->prob[BEHAVIOR_SAFE];
  return true;
}

void BehaviorInfer_BlitInput(uint16_t x, uint16_t y)
{
  static uint16_t row[BEHAVIOR_IN_W];
  uint32_t dx, dy;

  for (dy = 0U; dy < BEHAVIOR_IN_H; dy++)
  {
    for (dx = 0U; dx < BEHAVIOR_IN_W; dx++)
    {
      uint8_t g = s_input_u8[dy * BEHAVIOR_IN_W + dx];
      row[dx] = (uint16_t)(((uint16_t)(g >> 3) << 11) |
                           ((uint16_t)(g >> 2) << 5) |
                           (uint16_t)(g >> 3));
    }
    ST7735_DrawImageRGB565(x, (uint16_t)(y + dy), BEHAVIOR_IN_W, 1U, row);
  }
}
