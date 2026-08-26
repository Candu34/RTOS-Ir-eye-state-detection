/* USER CODE BEGIN Header */
/**
  ******************************************************************************
  * @file           : ST7735.h
  * @brief          : ST7735 LCD driver (SPI, HAL) - public interface
  ******************************************************************************
  */
/* USER CODE END Header */
#ifndef ST7735_H
#define ST7735_H

#include "main.h"
#include <stdint.h>

/* LCD control pins -----------------------------------------------------------*/
#define LCD_CS_GPIO_Port   GPIOE
#define LCD_CS_Pin         GPIO_PIN_11

#define LCD_DC_GPIO_Port   GPIOE
#define LCD_DC_Pin         GPIO_PIN_13

#define LCD_BL_GPIO_Port   GPIOE
#define LCD_BL_Pin         GPIO_PIN_10

#define LCD_CS_LOW()       HAL_GPIO_WritePin(LCD_CS_GPIO_Port, LCD_CS_Pin, GPIO_PIN_RESET)
#define LCD_CS_HIGH()      HAL_GPIO_WritePin(LCD_CS_GPIO_Port, LCD_CS_Pin, GPIO_PIN_SET)

#define LCD_DC_CMD()       HAL_GPIO_WritePin(LCD_DC_GPIO_Port, LCD_DC_Pin, GPIO_PIN_RESET)
#define LCD_DC_DATA()      HAL_GPIO_WritePin(LCD_DC_GPIO_Port, LCD_DC_Pin, GPIO_PIN_SET)

#define LCD_BL_ON()        HAL_GPIO_WritePin(LCD_BL_GPIO_Port, LCD_BL_Pin, GPIO_PIN_RESET)
#define LCD_BL_OFF()       HAL_GPIO_WritePin(LCD_BL_GPIO_Port, LCD_BL_Pin, GPIO_PIN_SET)

#define ST7735_WIDTH   160
#define ST7735_HEIGHT   80
#define ST7735_XSTART    1
#define ST7735_YSTART   26

#define COLOR_BLACK     0x0000
#define COLOR_WHITE     0xFFFF
#define COLOR_RED       0x07FF
#define COLOR_BLUE      0xF800
#define COLOR_GREEN     0x07E0

/* Public API -------------------------------------------------------------*/
void ST7735_Init(SPI_HandleTypeDef *hspi);
void ST7735_FillScreen(uint16_t color);
void ST7735_DrawPixel(uint16_t x, uint16_t y, uint16_t color);
void ST7735_DrawStringBig(uint16_t x, uint16_t y, const char *text, uint16_t color, uint16_t bg, uint8_t scale);

/** @brief Print label + zero-padded decimal, e.g. "EYE 0087". No printf/sprintf. */
void ST7735_PrintU32(uint16_t x, uint16_t y, const char *label, uint32_t value,
                     uint8_t digits, uint16_t color, uint16_t bg, uint8_t scale);

/** @brief Print label + zero-padded 8-digit hex, e.g. "CLK 1CA35F00". */
void ST7735_PrintHex32(uint16_t x, uint16_t y, const char *label, uint32_t value,
                       uint16_t color, uint16_t bg, uint8_t scale);

#endif /* ST7735_H */