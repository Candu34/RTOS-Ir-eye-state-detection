#ifndef BEHAVIOR_INFER_H
#define BEHAVIOR_INFER_H

#include <stdint.h>
#include <stdbool.h>

/* Model input, fixed by the trained network (see eye.h: AI_EYE_IN_1_*). */
#define BEHAVIOR_IN_W       64U
#define BEHAVIOR_IN_H       64U
#define BEHAVIOR_N_CLASSES   4U

/* Class order is the training folder order recorded in split_manifest.json.
   Renaming these without retraining silently relabels every prediction. */
enum {
  BEHAVIOR_SAFE    = 0,
  BEHAVIOR_TALKING = 1,
  BEHAVIOR_TEXTING = 2,
  BEHAVIOR_TURNING = 3
};

/* Set to 1 if the camera ends up on the driver's LEFT instead of the passenger
   side.  The model is not mirror-invariant: measured on the validation set,
   flipping the input drops accuracy from 0.84 to 0.20.  Flipping here costs
   nothing and is the correct fix for a mirrored mount - do NOT leave it at 0
   and hope. */
#define BEHAVIOR_MIRROR_X    0

typedef struct {
  uint8_t  top;                        /* argmax class index */
  uint8_t  confidence;                 /* winner's probability, 0..100 */
  uint8_t  safe_pct;                   /* P(SAFE), 0..100 - drives the alert */
  uint8_t  prob[BEHAVIOR_N_CLASSES];   /* all four, 0..100 */
  uint32_t ms;                         /* inference time, HAL ticks */
} BehaviorResult;

bool BehaviorInfer_Init(void);

/** @brief Full-frame QQVGA RGB565 -> 64x64 grayscale -> int8 -> argmax over 4. */
bool BehaviorInfer_Run(const uint8_t *frame, BehaviorResult *res);

/** @brief "SAFE" / "TALKING" / "TEXTING" / "TURNING"; uppercase A-Z only so it
  *        renders in the LCD font.  Returns "?" for an out-of-range index. */
const char *BehaviorInfer_Label(uint8_t cls);

/** @brief Draw the exact 64x64 buffer the model was just given, so it can be
  *        compared against a training image (CLAUDE.md section 8).  This is the
  *        check that would have caught the eye model's framing mismatch. */
void BehaviorInfer_BlitInput(uint16_t x, uint16_t y);

#endif /* BEHAVIOR_INFER_H */
