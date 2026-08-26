
#ifndef ST7735_IMAGE_H
#define ST7735_IMAGE_H

#include "ST7735.h"
#include <stdint.h>
#include <stdbool.h>


void ST7735_Image_Init(SPI_HandleTypeDef *hspi);


/** @brief Blit host-order RGB565 pixels, 1:1, no scaling. */
void ST7735_DrawImageRGB565(uint16_t x, uint16_t y, uint16_t w, uint16_t h,
                            const uint16_t *pixels);

/** @brief Blit a raw byte buffer (2 bytes/pixel), 1:1, no scaling. */
void ST7735_DrawImageBytes(uint16_t x, uint16_t y, uint16_t w, uint16_t h,
                           const uint8_t *bytes, bool swap_bytes);


void ST7735_DrawImageScaled(uint16_t x, uint16_t y, uint16_t dst_w, uint16_t dst_h,
                            const uint8_t *src, uint16_t src_w, uint16_t src_h,
                            uint16_t src_stride_px, bool swap_bytes);

void ST7735_DrawImageFitted(const uint8_t *src, uint16_t src_w, uint16_t src_h,
                            bool swap_bytes);


void ST7735_DrawTestPattern(void);

void ST7735_FillScreenFast(uint16_t color);

/** @brief Solid-fill an axis-aligned rectangle. */
void ST7735_FillRect(uint16_t x, uint16_t y, uint16_t w, uint16_t h, uint16_t color);

/** @brief 1px outline of an axis-aligned rectangle (four ST7735_FillRect calls). */
void ST7735_DrawRectOutline(uint16_t x, uint16_t y, uint16_t w, uint16_t h, uint16_t color);

#endif /* ST7735_IMAGE_H */