/**
  ******************************************************************************
  * @file    OV7725.h
  * @brief   OV7725 camera driver for STM32H750 via DCMI + DMA.
  *
  *          Rewritten from the OpenCR/AL422B-FIFO version. The external FIFO
  *          and all GPIO bit-banging are gone: DCMI captures frames in
  *          hardware and DMA writes them straight to SRAM.
  ******************************************************************************
  */
#ifndef OV7725_H
#define OV7725_H

#include "main.h"
#include <stdint.h>
#include <stdbool.h>

/* SCCB (I2C) 8-bit device address, already left-aligned for the HAL. */
#define OV7725_SCCB_ADDR    0x42U

/* Expected identity registers, used by OV7725_Probe(). */
#define OV7725_PID_VALUE    0x77U
#define OV7725_VER_VALUE    0x21U

/* Frame geometry -----------------------------------------------------------*/
#define OV7725_QVGA_WIDTH    320U
#define OV7725_QVGA_HEIGHT   240U
#define OV7725_QQVGA_WIDTH   160U
#define OV7725_QQVGA_HEIGHT  120U

/* RGB565 => 2 bytes per pixel. */
#define OV7725_QVGA_BYTES    (OV7725_QVGA_WIDTH  * OV7725_QVGA_HEIGHT  * 2U)
#define OV7725_QQVGA_BYTES   (OV7725_QQVGA_WIDTH * OV7725_QQVGA_HEIGHT * 2U)

#ifndef OV7725_MAX_FRAME_BYTES
#define OV7725_MAX_FRAME_BYTES  OV7725_QQVGA_BYTES
#endif

/* Number of frame buffers the driver owns (double buffering). */
#define OV7725_BUFFER_COUNT  2U

typedef enum
{
  OV7725_RES_QVGA  = 0,
  OV7725_RES_QQVGA = 1
} OV7725_Resolution_t;

typedef enum
{
  OV7725_OK          = 0,
  OV7725_ERR_I2C     = 1,   /* SCCB transfer failed - check wiring/pull-ups */
  OV7725_ERR_ID      = 2,   /* sensor answered but PID/VER did not match    */
  OV7725_ERR_DCMI    = 3,   /* HAL_DCMI_Start_DMA rejected the request      */
  OV7725_ERR_TIMEOUT = 4,   /* no frame completed within the timeout        */
  OV7725_ERR_PARAM   = 5,   /* bad argument / driver not initialised        */
  OV7725_ERR_BUSY    = 6    /* a capture is already running                 */
} OV7725_Status_t;

/**
  * @brief Board wiring. DCMI data/sync pins are configured by CubeMX; the
  *        pins listed here are the ones DCMI does NOT own.
  *
  * htim_xclk / xclk_channel drive the sensor's ~20 MHz master clock. The
  * OV7725 has no internal oscillator - with no XCLK it never produces PCLK,
  * and every capture times out. Configure the timer in CubeMX for 20 MHz at
  * 50% duty (e.g. 200 MHz timer clock => PSC = 0, ARR = 9, CCR = 5).
  *
  * pwdn_* and rst_* may be left NULL if those sensor pins are strapped in
  * hardware rather than driven by the MCU.
  */
typedef struct
{
  DCMI_HandleTypeDef *hdcmi;
  I2C_HandleTypeDef  *hi2c;
  TIM_HandleTypeDef  *htim_xclk;
  uint32_t            xclk_channel;   /* e.g. TIM_CHANNEL_1 */
  GPIO_TypeDef       *pwdn_port;      /* NULL if unused */
  uint16_t            pwdn_pin;
  GPIO_TypeDef       *rst_port;       /* NULL if unused */
  uint16_t            rst_pin;
} OV7725_Config_t;

/**
  * @brief Called from DCMI interrupt context when a frame is ready.
  *
  * ISR CONTEXT - keep it short. Do not call blocking FreeRTOS APIs here; use
  * the *FromISR variants. The frame buffer stays owned by your code until you
  * call OV7725_ReleaseFrame(), so it is safe to hand the pointer to a task.
  *
  * The cache has already been invalidated for this buffer before the call.
  */
typedef void (*OV7725_FrameCallback_t)(uint8_t *frame, uint32_t bytes);

/* Bring-up -----------------------------------------------------------------*/

/**
  * @brief Start XCLK, reset the sensor, verify identity, push the register
  *        table and configure DCMI framing. Call once after MX_*_Init().
  */
OV7725_Status_t OV7725_Init(const OV7725_Config_t *cfg, OV7725_Resolution_t res);

/**
  * @brief Read PID/VER over SCCB and compare against the expected values.
  *        Run this before anything else - it separates "I2C is broken" from
  *        "DCMI is broken", which are otherwise hard to tell apart.
  */
OV7725_Status_t OV7725_Probe(void);

/* Capture ------------------------------------------------------------------*/

/**
  * @brief Capture exactly one frame and block until it lands. Cache is
  *        invalidated before returning, so *frame is immediately readable.
  *
  * This is the bring-up path: call it, break in the debugger, inspect the
  * buffer. No interrupts to reason about beyond DCMI's own.
  */
OV7725_Status_t OV7725_CaptureSnapshot(uint8_t **frame, uint32_t timeout_ms);

/**
  * @brief Begin free-running capture. Each completed frame invokes cb from
  *        DCMI interrupt context with a buffer your code then owns.
  *
  * Capture into the next buffer resumes when you call OV7725_ReleaseFrame().
  * If no buffer is free when a frame completes, that frame is dropped and
  * OV7725_GetDroppedFrames() increments - dropping is deliberate, since a
  * missed frame is harmless where a half-overwritten one is not.
  */
OV7725_Status_t OV7725_StartContinuous(OV7725_FrameCallback_t cb);

/** @brief Stop free-running capture. */
OV7725_Status_t OV7725_Stop(void);

/** @brief Return a buffer to the driver once you are done reading it. */
void OV7725_ReleaseFrame(uint8_t *frame);

/* Introspection ------------------------------------------------------------*/

uint32_t OV7725_GetFrameBytes(void);
uint16_t OV7725_GetWidth(void);
uint16_t OV7725_GetHeight(void);
uint32_t OV7725_GetDroppedFrames(void);
uint32_t OV7725_GetErrorCount(void);

/* Register access ----------------------------------------------------------*/

OV7725_Status_t OV7725_WriteReg(uint8_t reg, uint8_t value);
OV7725_Status_t OV7725_ReadReg(uint8_t reg, uint8_t *value);

#endif /* OV7725_H */