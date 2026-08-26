#include "EyeInfer.h"
#include "Ov7725.h"
#include "network.h"
#include "network_data.h"
#include "stm32h7xx_hal.h"

static AI_ALIGNED(32) ai_u8 s_activations[AI_NETWORK_DATA_ACTIVATIONS_SIZE];
static ai_handle s_network = AI_HANDLE_NULL;
static uint8_t s_ready;

static ai_i8 rgb565_to_int8(uint8_t b0, uint8_t b1)
{
  uint16_t pix = ((uint16_t)b0 << 8) | (uint16_t)b1;
  uint8_t r5 = (uint8_t)(pix >> 11);
  uint8_t g6 = (uint8_t)((pix >> 5) & 0x3FU);
  uint8_t b5 = (uint8_t)(pix & 0x1FU);
  uint8_t r8 = (uint8_t)((r5 << 3) | (r5 >> 2));
  uint8_t g8 = (uint8_t)((g6 << 2) | (g6 >> 4));
  uint8_t b8 = (uint8_t)((b5 << 3) | (b5 >> 2));
  uint8_t gray = (uint8_t)(((uint16_t)77U * r8 + (uint16_t)150U * g8 + (uint16_t)29U * b8) >> 8);
  return (ai_i8)((int16_t)gray - 128);
}

static void fill_input(const uint8_t *frame, ai_i8 *dst)
{
  uint16_t src_w = OV7725_GetWidth();
  uint32_t x, y;

  for (y = 0U; y < EYE_CROP_H; y++)
  {
    const uint8_t *row = &frame[(((uint32_t)EYE_CROP_Y + y) * (uint32_t)src_w + EYE_CROP_X) * 2U];
    for (x = 0U; x < EYE_CROP_W; x++)
    {
      dst[y * EYE_CROP_W + x] = rgb565_to_int8(row[x * 2U], row[x * 2U + 1U]);
    }
  }
}

bool EyeInfer_Init(void)
{
  ai_error err;
  const ai_handle acts[1] = { s_activations };

  s_ready = 0U;
  s_network = AI_HANDLE_NULL;

  err = ai_network_create_and_init(&s_network, acts, NULL);
  if (err.type != AI_ERROR_NONE)
  {
    return false;
  }

  s_ready = 1U;
  return true;
}

bool EyeInfer_Run(const uint8_t *frame, uint16_t *closed_x100, uint32_t *ms)
{
  ai_buffer *in;
  ai_buffer *out;
  ai_i32 n;
  uint32_t t0;
  int32_t q;

  if ((s_ready == 0U) || (frame == NULL) || (closed_x100 == NULL) || (ms == NULL))
  {
    return false;
  }

  in = ai_network_inputs_get(s_network, NULL);
  if ((in == NULL) || (in->data == NULL))
  {
    return false;
  }

  fill_input(frame, (ai_i8 *)in->data);

  out = ai_network_outputs_get(s_network, NULL);

  t0 = HAL_GetTick();
  n = ai_network_run(s_network, in, out);
  *ms = HAL_GetTick() - t0;

  if (n <= 0)
  {
    return false;
  }

  out = ai_network_outputs_get(s_network, NULL);
  if ((out == NULL) || (out->data == NULL))
  {
    return false;
  }

  /* QLinear(0.003906250, -128): pct = round((q/256)*100), q = out + 128. */
  q = (int32_t)(*((ai_i8 *)out->data)) + 128;
  *closed_x100 = (uint16_t)(((uint32_t)q * 100U + 128U) / 256U);
  return true;
}
