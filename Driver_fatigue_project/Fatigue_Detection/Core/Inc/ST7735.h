#ifndef __ST7735_H__
#define __ST7735_H__

#include "fonts.h"
#include "stm32h7xx_hal.h"  
#include <stdbool.h>

extern SPI_HandleTypeDef hspi2;  
#define ST7735_SPI_PORT hspi2

/****** PIN DEFINES  ******/
#define CS_PORT  GPIOE
#define CS_PIN   GPIO_PIN_11    // PE11 - LCD_CS

#define DC_PORT  GPIOC
#define DC_PIN   GPIO_PIN_13    // PC13 - LCD_WR_RS (Data/Command)

#define RST_PORT GPIOD
#define RST_PIN  GPIO_PIN_1     // PD1 - Reset (you can change to PD2 if preferred)

// Optional: Backlight and Power control
#define LCD_LED_PORT GPIOE
#define LCD_LED_PIN  GPIO_PIN_10  // PE10 - LCD_LED

#define LCD_PWR_PORT GPIOE
#define LCD_PWR_PIN  GPIO_PIN_1   // PE1 - LCD_PWR

/****** TFT DEFINES ******/
//#define ST7735_IS_160X80 1
//#define ST7735_IS_128X128 1
#define ST7735_IS_160X128 1
#define ST7735_WIDTH  162
#define ST7735_HEIGHT 132

#define DELAY 0x80

// Color definitions
#define BLACK   0x0000
#define BLUE    0x001F
#define RED     0xF800
#define GREEN   0x07E0
#define CYAN    0x07FF
#define MAGENTA 0xF81F
#define YELLOW  0xFFE0
#define WHITE   0xFFFF
#define color565(r, g, b) (((r & 0xF8) << 8) | ((g & 0xFC) << 3) | ((b & 0xF8) >> 3))

// Function prototypes
void ST7735_Select(void);
void ST7735_WriteCommand(uint8_t cmd);
void ST7735_WriteData(uint8_t data);

void ST7735_Unselect(void);
void ST7735_Init(uint8_t rotation);
void ST7735_SetRotation(uint8_t m);
void ST7735_DrawPixel(uint16_t x, uint16_t y, uint16_t color);
void ST7735_WriteString(uint16_t x, uint16_t y, const char* str, FontDef font, uint16_t color, uint16_t bgcolor);
void ST7735_WriteChar(uint16_t x, uint16_t y, char ch, FontDef font, uint16_t color, uint16_t bgcolor);
void ST7735_FillRectangle(uint16_t x, uint16_t y, uint16_t w, uint16_t h, uint16_t color);
void ST7735_FillScreen(uint16_t color);
void ST7735_DrawImage(uint16_t x, uint16_t y, uint16_t w, uint16_t h, const uint16_t* data);
void ST7735_InvertColors(bool invert);

// Optional: Backlight control
void ST7735_SetBacklight(uint8_t state);
void ST7735_SetPower(uint8_t state);

#endif // __ST7735_H__