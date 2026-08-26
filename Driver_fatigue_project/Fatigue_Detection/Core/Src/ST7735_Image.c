/**
  ******************************************************************************
  * @file    ST7735_Image.c
  * @brief   Fast RGB565 image blitting for the ST7735.
  ******************************************************************************
  */

#include "ST7735_Image.h"

static SPI_HandleTypeDef *img_spi = NULL;

static uint8_t line_buf[ST7735_WIDTH * 2];

void ST7735_Image_Init(SPI_HandleTypeDef *hspi)
{
  img_spi = hspi;
}


static void img_write_command(uint8_t cmd)
{
  LCD_DC_CMD();
  LCD_CS_LOW();
  HAL_SPI_Transmit(img_spi, &cmd, 1, HAL_MAX_DELAY);
  LCD_CS_HIGH();
}

static void img_write_data(uint8_t *data, uint16_t size)
{
  LCD_DC_DATA();
  LCD_CS_LOW();
  HAL_SPI_Transmit(img_spi, data, size, HAL_MAX_DELAY);
  LCD_CS_HIGH();
}

static void img_set_window(uint16_t x0, uint16_t y0, uint16_t x1, uint16_t y1)
{
  uint8_t buf[4];
  x0 += ST7735_XSTART; x1 += ST7735_XSTART;
  y0 += ST7735_YSTART; y1 += ST7735_YSTART;

  img_write_command(0x2A);
  buf[0] = (uint8_t)(x0 >> 8); buf[1] = (uint8_t)(x0 & 0xFF);
  buf[2] = (uint8_t)(x1 >> 8); buf[3] = (uint8_t)(x1 & 0xFF);
  img_write_data(buf, 4);

  img_write_command(0x2B);
  buf[0] = (uint8_t)(y0 >> 8); buf[1] = (uint8_t)(y0 & 0xFF);
  buf[2] = (uint8_t)(y1 >> 8); buf[3] = (uint8_t)(y1 & 0xFF);
  img_write_data(buf, 4);

  img_write_command(0x2C);
}

static bool img_begin_rect(uint16_t x, uint16_t y, uint16_t w, uint16_t h)
{
  uint16_t hw_x0, hw_x1, hw_y0, hw_y1;

  if ((img_spi == NULL) || (w == 0U) || (h == 0U))       { return false; }
  if ((x >= ST7735_WIDTH) || (y >= ST7735_HEIGHT))       { return false; }
  if ((uint32_t)x + w > ST7735_WIDTH)                    { return false; }
  if ((uint32_t)y + h > ST7735_HEIGHT)                   { return false; }

  hw_x0 = (uint16_t)((ST7735_WIDTH  - 1U) - (x + w - 1U));
  hw_x1 = (uint16_t)((ST7735_WIDTH  - 1U) - x);
  hw_y0 = (uint16_t)((ST7735_HEIGHT - 1U) - (y + h - 1U));
  hw_y1 = (uint16_t)((ST7735_HEIGHT - 1U) - y);

  img_set_window(hw_x0, hw_y0, hw_x1, hw_y1);
  return true;
}

static inline void img_stream_begin(void)
{
  LCD_DC_DATA();
  LCD_CS_LOW();
}

static inline void img_stream_row(uint16_t bytes)
{
  HAL_SPI_Transmit(img_spi, line_buf, bytes, HAL_MAX_DELAY);
}

static inline void img_stream_end(void)
{
  LCD_CS_HIGH();
}


void ST7735_DrawImageRGB565(uint16_t x, uint16_t y, uint16_t w, uint16_t h,
                            const uint16_t *pixels)
{
  int32_t sy, sx;
  uint16_t n;

  if ((pixels == NULL) || !img_begin_rect(x, y, w, h)) { return; }

  img_stream_begin();

  for (sy = (int32_t)h - 1; sy >= 0; sy--)
  {
    n = 0U;
    for (sx = (int32_t)w - 1; sx >= 0; sx--)
    {
      uint16_t c = pixels[(uint32_t)sy * w + (uint32_t)sx];
      line_buf[n++] = (uint8_t)(c >> 8);
      line_buf[n++] = (uint8_t)(c & 0xFF);
    }
    img_stream_row(n);
  }

  img_stream_end();
}

void ST7735_DrawImageBytes(uint16_t x, uint16_t y, uint16_t w, uint16_t h,
                           const uint8_t *bytes, bool swap_bytes)
{
  int32_t sy, sx;
  uint16_t n;

  if ((bytes == NULL) || !img_begin_rect(x, y, w, h)) { return; }

  img_stream_begin();

  for (sy = (int32_t)h - 1; sy >= 0; sy--)
  {
    const uint8_t *row = &bytes[(uint32_t)sy * w * 2U];
    n = 0U;
    for (sx = (int32_t)w - 1; sx >= 0; sx--)
    {
      uint8_t b0 = row[(uint32_t)sx * 2U];
      uint8_t b1 = row[(uint32_t)sx * 2U + 1U];
      if (swap_bytes) { line_buf[n++] = b1; line_buf[n++] = b0; }
      else            { line_buf[n++] = b0; line_buf[n++] = b1; }
    }
    img_stream_row(n);
  }

  img_stream_end();
}


void ST7735_DrawImageScaled(uint16_t x, uint16_t y, uint16_t dst_w, uint16_t dst_h,
                            const uint8_t *src, uint16_t src_w, uint16_t src_h,
                            uint16_t src_stride_px, bool swap_bytes)
{
  int32_t dy, dx;
  uint16_t n;

  if ((src == NULL) || (src_w == 0U) || (src_h == 0U))        { return; }
  if (src_stride_px == 0U) { src_stride_px = src_w; }
  if (!img_begin_rect(x, y, dst_w, dst_h))                   { return; }

  img_stream_begin();

  for (dy = (int32_t)dst_h - 1; dy >= 0; dy--)
  {
    uint32_t sy  = ((uint32_t)dy * src_h) / dst_h;
    const uint8_t *row = &src[sy * src_stride_px * 2U];

    n = 0U;
    for (dx = (int32_t)dst_w - 1; dx >= 0; dx--)
    {
      uint32_t sx = ((uint32_t)dx * src_w) / dst_w;
      uint8_t b0 = row[sx * 2U];
      uint8_t b1 = row[sx * 2U + 1U];
      if (swap_bytes) { line_buf[n++] = b1; line_buf[n++] = b0; }
      else            { line_buf[n++] = b0; line_buf[n++] = b1; }
    }
    img_stream_row(n);
  }

  img_stream_end();
}


void ST7735_DrawImageFitted(const uint8_t *src, uint16_t src_w, uint16_t src_h,
                            bool swap_bytes)
{
  uint16_t crop_w, crop_h, off_x, off_y;
  const uint8_t *origin;

  if ((src == NULL) || (src_w == 0U) || (src_h == 0U)) { return; }


  if ((uint32_t)src_w * ST7735_HEIGHT > (uint32_t)src_h * ST7735_WIDTH)
  {

    crop_h = src_h;
    crop_w = (uint16_t)(((uint32_t)src_h * ST7735_WIDTH) / ST7735_HEIGHT);
  }
  else
  {
    crop_w = src_w;
    crop_h = (uint16_t)(((uint32_t)src_w * ST7735_HEIGHT) / ST7735_WIDTH);
  }

  off_x = (uint16_t)((src_w - crop_w) / 2U);
  off_y = (uint16_t)((src_h - crop_h) / 2U);

  origin = &src[((uint32_t)off_y * src_w + off_x) * 2U];

  ST7735_DrawImageScaled(0, 0, ST7735_WIDTH, ST7735_HEIGHT,
                         origin, crop_w, crop_h, src_w, swap_bytes);
}


void ST7735_FillScreenFast(uint16_t color)
{
  uint16_t i, row;

  if (!img_begin_rect(0, 0, ST7735_WIDTH, ST7735_HEIGHT)) { return; }

  for (i = 0U; i < ST7735_WIDTH; i++)
  {
    line_buf[i * 2U]      = (uint8_t)(color >> 8);
    line_buf[i * 2U + 1U] = (uint8_t)(color & 0xFF);
  }

  img_stream_begin();
  for (row = 0U; row < ST7735_HEIGHT; row++)
  {
    img_stream_row(ST7735_WIDTH * 2U);
  }
  img_stream_end();
}

void ST7735_FillRect(uint16_t x, uint16_t y, uint16_t w, uint16_t h, uint16_t color)
{
  uint16_t i, row;

  if (!img_begin_rect(x, y, w, h)) { return; }

  for (i = 0U; i < w; i++)
  {
    line_buf[i * 2U]      = (uint8_t)(color >> 8);
    line_buf[i * 2U + 1U] = (uint8_t)(color & 0xFF);
  }

  img_stream_begin();
  for (row = 0U; row < h; row++)
  {
    img_stream_row((uint16_t)(w * 2U));
  }
  img_stream_end();
}

void ST7735_DrawRectOutline(uint16_t x, uint16_t y, uint16_t w, uint16_t h, uint16_t color)
{
  if ((w == 0U) || (h == 0U)) { return; }

  ST7735_FillRect(x, y, w, 1U, color);                      /* top    */
  ST7735_FillRect(x, (uint16_t)(y + h - 1U), w, 1U, color);  /* bottom */
  ST7735_FillRect(x, y, 1U, h, color);                       /* left   */
  ST7735_FillRect((uint16_t)(x + w - 1U), y, 1U, h, color);  /* right  */
}

void ST7735_DrawTestPattern(void)
{
  static const uint16_t bars[8] = {
    0xFFFF, /* white   */
    0xFFE0, /* yellow  */
    0x07FF, /* cyan    */
    0x07E0, /* green   */
    0xF81F, /* magenta */
    0xF800, /* red     */
    0x001F, /* blue    */
    0x0000  /* black   */
  };

  const uint16_t bar_h  = ST7735_HEIGHT / 2U;          /* 40 */
  const uint16_t ramp_h = ST7735_HEIGHT - bar_h;       /* 40 */
  int32_t ly, lx;
  uint16_t n;

  if (!img_begin_rect(0, 0, ST7735_WIDTH, ST7735_HEIGHT)) { return; }

  img_stream_begin();

  /* Emit logical rows bottom-to-top, pixels right-to-left. */
  for (ly = (int32_t)ST7735_HEIGHT - 1; ly >= 0; ly--)
  {
    n = 0U;
    for (lx = (int32_t)ST7735_WIDTH - 1; lx >= 0; lx--)
    {
      uint16_t c;

      if (ly < (int32_t)bar_h)
      {
        /* Top half: eight vertical colour bars. */
        c = bars[((uint32_t)lx * 8U) / ST7735_WIDTH];
      }
      else
      {
        /* Bottom half: horizontal greyscale ramp, 0 -> 31 in 5-bit steps. */
        uint16_t g5 = (uint16_t)(((uint32_t)lx * 32U) / ST7735_WIDTH);
        uint16_t g6 = (uint16_t)(g5 << 1);
        c = (uint16_t)((g5 << 11) | (g6 << 5) | g5);
      }

      /* 8x8 solid marker in the logical top-left corner - orientation check. */
      if ((lx < 8) && (ly < 8)) { c = 0xF81F; }

      /* 1px white border - proves XSTART/YSTART are right. A missing edge
         means the offsets are wrong for your panel variant. */
      if ((lx == 0) || (lx == (int32_t)ST7735_WIDTH - 1) ||
          (ly == 0) || (ly == (int32_t)ST7735_HEIGHT - 1))
      {
        c = 0xFFFF;
      }

      line_buf[n++] = (uint8_t)(c >> 8);
      line_buf[n++] = (uint8_t)(c & 0xFF);

      (void)ramp_h;
    }
    img_stream_row(n);
  }

  img_stream_end();
}