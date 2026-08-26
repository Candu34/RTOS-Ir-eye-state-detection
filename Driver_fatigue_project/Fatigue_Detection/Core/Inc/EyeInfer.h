#ifndef EYE_INFER_H
#define EYE_INFER_H

#include <stdint.h>
#include <stdbool.h>

/* Fixed centre crop in camera (QQVGA 160x120) coordinates. */
#define EYE_CROP_W  64U
#define EYE_CROP_H  64U
#define EYE_CROP_X  48U
#define EYE_CROP_Y  28U

/* Fitted preview is a 160x80 window with off_y = 20, 1:1 scale. */
#define EYE_CROP_LCD_X  48U
#define EYE_CROP_LCD_Y   8U

bool EyeInfer_Init(void);
bool EyeInfer_Run(const uint8_t *frame, uint16_t *closed_x100, uint32_t *ms);

#endif /* EYE_INFER_H */
