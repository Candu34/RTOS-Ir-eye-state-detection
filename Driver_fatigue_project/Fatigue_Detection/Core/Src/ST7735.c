
/**
  ******************************************************************************
  * @file           : ST7735.c
  * @brief          : ST7735 LCD driver (SPI, HAL) - implementation
  ******************************************************************************
  */

#include "ST7735.h"
#include <string.h>

static SPI_HandleTypeDef *hspi7735;

static void ST7735_WriteCommand(uint8_t cmd)
{
  LCD_DC_CMD();
  LCD_CS_LOW();
  HAL_SPI_Transmit(hspi7735, &cmd, 1, HAL_MAX_DELAY);
  LCD_CS_HIGH();
}

static void ST7735_WriteData8(uint8_t data)
{
  LCD_DC_DATA();
  LCD_CS_LOW();
  HAL_SPI_Transmit(hspi7735, &data, 1, HAL_MAX_DELAY);
  LCD_CS_HIGH();
}

static void ST7735_WriteDataBuffer(uint8_t *data, uint16_t size)
{
  LCD_DC_DATA();
  LCD_CS_LOW();
  HAL_SPI_Transmit(hspi7735, data, size, HAL_MAX_DELAY);
  LCD_CS_HIGH();
}

static void ST7735_SetAddressWindow(uint16_t x0, uint16_t y0, uint16_t x1, uint16_t y1)
{
  uint8_t buf[4];
  x0 += ST7735_XSTART; x1 += ST7735_XSTART;
  y0 += ST7735_YSTART; y1 += ST7735_YSTART;

  ST7735_WriteCommand(0x2A);
  buf[0] = (uint8_t)(x0 >> 8); buf[1] = (uint8_t)(x0 & 0xFF);
  buf[2] = (uint8_t)(x1 >> 8); buf[3] = (uint8_t)(x1 & 0xFF);
  ST7735_WriteDataBuffer(buf, 4);

  ST7735_WriteCommand(0x2B);
  buf[0] = (uint8_t)(y0 >> 8); buf[1] = (uint8_t)(y0 & 0xFF);
  buf[2] = (uint8_t)(y1 >> 8); buf[3] = (uint8_t)(y1 & 0xFF);
  ST7735_WriteDataBuffer(buf, 4);

  ST7735_WriteCommand(0x2C);
}

void ST7735_FillScreen(uint16_t color)
{
  uint32_t pixels = ST7735_WIDTH * ST7735_HEIGHT;
  uint8_t data[2] = { (uint8_t)(color >> 8), (uint8_t)(color & 0xFF) };

  ST7735_SetAddressWindow(0, 0, ST7735_WIDTH - 1, ST7735_HEIGHT - 1);
  LCD_DC_DATA();
  LCD_CS_LOW();
  for (uint32_t i = 0; i < pixels; i++) {
    HAL_SPI_Transmit(hspi7735, data, 2, HAL_MAX_DELAY);
  }
  LCD_CS_HIGH();
}

void ST7735_Init(SPI_HandleTypeDef *hspi)
{
  hspi7735 = hspi;

  ST7735_WriteCommand(0x01); HAL_Delay(150);
  ST7735_WriteCommand(0x11); HAL_Delay(150);

  ST7735_WriteCommand(0xB1);
  uint8_t frm[] = {0x01, 0x2C, 0x2D};
  ST7735_WriteDataBuffer(frm, 3);
  ST7735_WriteCommand(0xB2);
  ST7735_WriteDataBuffer(frm, 3);
  ST7735_WriteCommand(0xB3);
  uint8_t frm3[] = {0x01, 0x2C, 0x2D, 0x01, 0x2C, 0x2D};
  ST7735_WriteDataBuffer(frm3, 6);

  ST7735_WriteCommand(0xB4); ST7735_WriteData8(0x07);

  ST7735_WriteCommand(0xC0);
  uint8_t pw1[] = {0xA2, 0x02, 0x84}; ST7735_WriteDataBuffer(pw1, 3);
  ST7735_WriteCommand(0xC1); ST7735_WriteData8(0xC5);
  ST7735_WriteCommand(0xC2);
  uint8_t pw3[] = {0x0A, 0x00}; ST7735_WriteDataBuffer(pw3, 2);
  ST7735_WriteCommand(0xC3);
  uint8_t pw4[] = {0x8A, 0x2A}; ST7735_WriteDataBuffer(pw4, 2);
  ST7735_WriteCommand(0xC4);
  uint8_t pw5[] = {0x8A, 0xEE}; ST7735_WriteDataBuffer(pw5, 2);
  ST7735_WriteCommand(0xC5); ST7735_WriteData8(0x14);

  ST7735_WriteCommand(0x3A); ST7735_WriteData8(0x05);
  ST7735_WriteCommand(0x36); ST7735_WriteData8(0x78);

  ST7735_WriteCommand(0xE0);
  uint8_t gp[] = {0x02,0x1C,0x07,0x12,0x37,0x32,0x29,0x2D,0x29,0x25,0x2B,0x39,0x00,0x01,0x03,0x10};
  ST7735_WriteDataBuffer(gp, 16);
  ST7735_WriteCommand(0xE1);
  uint8_t gn[] = {0x03,0x1D,0x07,0x06,0x2E,0x2C,0x29,0x2D,0x2E,0x2E,0x37,0x3F,0x00,0x00,0x02,0x10};
  ST7735_WriteDataBuffer(gn, 16);

  ST7735_WriteCommand(0x21);

  ST7735_WriteCommand(0x13);
  ST7735_WriteCommand(0x29);
  HAL_Delay(100);
}

void ST7735_DrawPixel(uint16_t x, uint16_t y, uint16_t color)
{
  if (x >= ST7735_WIDTH || y >= ST7735_HEIGHT) return;

  uint16_t hw_x = (ST7735_WIDTH  - 1) - x;
  uint16_t hw_y = (ST7735_HEIGHT - 1) - y;

  uint8_t data[2] = { (uint8_t)(color >> 8), (uint8_t)(color & 0xFF) };
  ST7735_SetAddressWindow(hw_x, hw_y, hw_x, hw_y);
  LCD_DC_DATA();
  LCD_CS_LOW();
  HAL_SPI_Transmit(hspi7735, data, 2, HAL_MAX_DELAY);
  LCD_CS_HIGH();
}

static const uint8_t font_space[7] = {0,0,0,0,0,0,0};
static const uint8_t font_let[7]   = {0x1F,0x1F,0x1F,0x1F,0x1F,0x1F,0x1F};

static const uint8_t font_A[7] = {0x0E,0x11,0x11,0x1F,0x11,0x11,0x11};
static const uint8_t font_B[7] = {0x1E,0x11,0x11,0x1E,0x11,0x11,0x1E};
static const uint8_t font_C[7] = {0x0E,0x11,0x10,0x10,0x10,0x11,0x0E};
static const uint8_t font_D[7] = {0x1E,0x11,0x11,0x11,0x11,0x11,0x1E};
static const uint8_t font_E[7] = {0x1F,0x10,0x10,0x1E,0x10,0x10,0x1F};
static const uint8_t font_H[7] = {0x11,0x11,0x11,0x1F,0x11,0x11,0x11};
static const uint8_t font_L[7] = {0x10,0x10,0x10,0x10,0x10,0x10,0x1F};
static const uint8_t font_O[7] = {0x0E,0x11,0x11,0x11,0x11,0x11,0x0E};
static const uint8_t font_R[7] = {0x1E,0x11,0x11,0x1E,0x14,0x12,0x11};
static const uint8_t font_W[7] = {0x11,0x11,0x11,0x15,0x15,0x1B,0x11};
static const uint8_t font_F[7] = {0x1F,0x10,0x10,0x1E,0x10,0x10,0x10};
static const uint8_t font_G[7] = {0x0E,0x11,0x10,0x17,0x11,0x11,0x0F};
static const uint8_t font_I[7] = {0x1F,0x04,0x04,0x04,0x04,0x04,0x1F};
static const uint8_t font_J[7] = {0x01,0x01,0x01,0x01,0x11,0x11,0x0E};
static const uint8_t font_K[7] = {0x11,0x12,0x14,0x18,0x14,0x12,0x11};
static const uint8_t font_M[7] = {0x11,0x1B,0x15,0x15,0x11,0x11,0x11};
static const uint8_t font_N[7] = {0x11,0x19,0x19,0x15,0x13,0x13,0x11};
static const uint8_t font_P[7] = {0x1E,0x11,0x11,0x1E,0x10,0x10,0x10};
static const uint8_t font_Q[7] = {0x0E,0x11,0x11,0x11,0x15,0x12,0x0D};
static const uint8_t font_S[7] = {0x0F,0x10,0x10,0x0E,0x01,0x01,0x1E};
static const uint8_t font_T[7] = {0x1F,0x04,0x04,0x04,0x04,0x04,0x04};
static const uint8_t font_U[7] = {0x11,0x11,0x11,0x11,0x11,0x11,0x0E};
static const uint8_t font_V[7] = {0x11,0x11,0x11,0x11,0x11,0x0A,0x04};
static const uint8_t font_X[7] = {0x11,0x11,0x0A,0x04,0x0A,0x11,0x11};
static const uint8_t font_Y[7] = {0x11,0x11,0x0A,0x04,0x04,0x04,0x04};
static const uint8_t font_Z[7] = {0x1F,0x01,0x02,0x04,0x08,0x10,0x1F};
static const uint8_t font_0[7] = {0x0E,0x11,0x13,0x15,0x19,0x11,0x0E};
static const uint8_t font_1[7] = {0x04,0x0C,0x04,0x04,0x04,0x04,0x0E};
static const uint8_t font_2[7] = {0x0E,0x11,0x01,0x02,0x04,0x08,0x1F};
static const uint8_t font_3[7] = {0x1F,0x02,0x04,0x02,0x01,0x11,0x0E};
static const uint8_t font_4[7] = {0x02,0x06,0x0A,0x12,0x1F,0x02,0x02};
static const uint8_t font_5[7] = {0x1F,0x10,0x1E,0x01,0x01,0x11,0x0E};
static const uint8_t font_6[7] = {0x06,0x08,0x10,0x1E,0x11,0x11,0x0E};
static const uint8_t font_7[7] = {0x1F,0x01,0x02,0x04,0x08,0x08,0x08};
static const uint8_t font_8[7] = {0x0E,0x11,0x11,0x0E,0x11,0x11,0x0E};
static const uint8_t font_9[7] = {0x0E,0x11,0x11,0x0F,0x01,0x02,0x0C};

static const uint8_t* ST7735_GetFont5x7(char c)
{
  if (c >= 'a' && c <= 'z') c = (char)(c - 'a' + 'A');
  switch (c) {
    case 'A': return font_A;
    case 'B': return font_B;
    case 'C': return font_C;
    case 'D': return font_D;
    case 'E': return font_E;
    case 'H': return font_H;
    case 'L': return font_L;
    case 'O': return font_O;
    case 'R': return font_R;
    case 'W': return font_W;
    case 'F': return font_F;
    case 'G': return font_G;
    case 'I': return font_I;
    case 'J': return font_J;  
    case 'K': return font_K;
    case 'M': return font_M;
    case 'N': return font_N;
    case 'P': return font_P;
    case 'Q': return font_Q;
    case 'S': return font_S;
    case 'T': return font_T;
    case 'U': return font_U;
    case 'V': return font_V;
    case 'X': return font_X;
    case 'Y': return font_Y;
    case 'Z': return font_Z;
    case '0': return font_0;
    case '1': return font_1;
    case '2': return font_2;
    case '3': return font_3;
    case '4': return font_4;
    case '5': return font_5;
    case '6': return font_6;
    case '7': return font_7;
    case '8': return font_8;
    case '9': return font_9;
    case ' ': return font_space;
    default:  return font_let;
  }
}

void ST7735_DrawStringBig(uint16_t x, uint16_t y, const char *text, uint16_t color, uint16_t bg, uint8_t scale)
{
  uint16_t start_x = x;
  while (*text)
  {
    char c = *text++;
    if (c == '\n') { y += (8 * scale); x = start_x; continue; }

    const uint8_t *glyph = ST7735_GetFont5x7(c);
    for (uint8_t row = 0; row < 7; row++) {
      uint8_t bits = glyph[row];
      for (uint8_t col = 0; col < 5; col++) {
        uint8_t mask = (uint8_t)(1U << (4 - col));
        uint16_t px_color = (bits & mask) ? color : bg;
        for (uint8_t dy = 0; dy < scale; dy++) {
          for (uint8_t dx = 0; dx < scale; dx++) {
            ST7735_DrawPixel(x + col*scale + dx, y + row*scale + dy, px_color);
          }
        }
      }
    }
    x += (6 * scale);
  }
}

void ST7735_PrintU32(uint16_t x, uint16_t y, const char *label, uint32_t value,
                     uint8_t digits, uint16_t color, uint16_t bg, uint8_t scale)
{
  char buf[24];
  uint8_t len = 0;

  while (label[len] && (len < sizeof(buf) - 1U)) { buf[len] = label[len]; len++; }
  if (digits > (sizeof(buf) - 1U - len)) { digits = (uint8_t)(sizeof(buf) - 1U - len); }

  for (uint8_t i = 0; i < digits; i++)
  {
    uint32_t div = 1U;
    for (uint8_t j = 1U; j < (uint8_t)(digits - i); j++) { div *= 10U; }
    buf[len + i] = (char)('0' + ((value / div) % 10U));
  }
  buf[len + digits] = '\0';

  ST7735_DrawStringBig(x, y, buf, color, bg, scale);
}

void ST7735_PrintHex32(uint16_t x, uint16_t y, const char *label, uint32_t value,
                       uint16_t color, uint16_t bg, uint8_t scale)
{
  static const char hex_digits[] = "0123456789ABCDEF";
  char buf[24];
  uint8_t len = 0;

  while (label[len] && (len < sizeof(buf) - 1U)) { buf[len] = label[len]; len++; }
  for (int8_t i = 7; (i >= 0) && (len < sizeof(buf) - 1U); i--)
  {
    buf[len++] = hex_digits[(value >> (i * 4)) & 0xFU];
  }
  buf[len] = '\0';

  ST7735_DrawStringBig(x, y, buf, color, bg, scale);
}
