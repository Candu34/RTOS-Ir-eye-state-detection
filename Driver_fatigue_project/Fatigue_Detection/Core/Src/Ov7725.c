/**
  ******************************************************************************
  * @file    OV7725.c
  * @brief   OV7725 camera driver for STM32H750 via DCMI + DMA.
  ******************************************************************************
  */

#include "OV7725.h"
#include <string.h>


#define OV7725_BUF_ATTR __attribute__((section(".camera_buffers"), aligned(32)))

static uint8_t OV7725_BUF_ATTR camera_buffer[OV7725_BUFFER_COUNT][OV7725_MAX_FRAME_BYTES];

/* ---------------------------------------------------------------------------
 * Driver state
 * ------------------------------------------------------------------------- */
static OV7725_Config_t     cam_cfg;
static bool                cam_ready         = false;
static OV7725_Resolution_t cam_res           = OV7725_RES_QVGA;
static uint32_t            cam_frame_bytes   = OV7725_QVGA_BYTES;
static uint16_t            cam_width         = OV7725_QVGA_WIDTH;
static uint16_t            cam_height        = OV7725_QVGA_HEIGHT;

/* Ownership: true means the driver may capture into that buffer. */
static volatile bool       buf_free[OV7725_BUFFER_COUNT] = { true, true };
static volatile uint8_t    active_buf        = 0;

static volatile bool       frame_ready       = false;  /* snapshot handshake  */
static volatile bool       continuous_mode   = false;
static volatile bool       capture_running   = false;
static volatile uint32_t   dropped_frames    = 0;
static volatile uint32_t   error_count       = 0;


volatile uint32_t ov_dbg_cr    = 0;
volatile uint32_t ov_dbg_risr  = 0;
volatile uint32_t ov_dbg_dmasr = 0;
volatile uint32_t ov_dbg_ndtr  = 0;
volatile uint32_t ov_dbg_hal   = 0;
volatile uint32_t ov_dbg_lisr = 0;

static OV7725_FrameCallback_t frame_cb       = NULL;


#define OV7725_REG_NUM 79U


// Sensor register values from the OV7725 datasheet
static const uint8_t OV7725_Reg[OV7725_REG_NUM][2] =
{
  {0x2a,0x00}, {0x11,0x00}, {0x0D,0xF1}, {0x12,0x46}, {0x17,0x3F},
  {0x18,0x50}, {0x19,0x03}, {0x1A,0x78}, {0x32,0x80}, {0xAC,0xff},
  {0x42,0x7f}, {0x4d,0x00}, {0x63,0xf0}, {0x64,0xff}, {0x65,0x00},
  {0x66,0x10}, {0x67,0x00}, {0x69,0x5C}, {0x13,0x8F}, {0x0d,0x41},
  {0x0f,0x43}, {0x14,0x4A}, {0x22,0xFF}, {0x23,0x01}, {0x24,0x34},
  {0x25,0x3c}, {0x26,0xa1}, {0x2b,0x00}, {0x6b,0xaa}, {0x90,0x0a},
  {0x91,0x01}, {0x92,0x01}, {0x93,0x01}, {0x94,0x5f}, {0x95,0x53},
  {0x96,0x11}, {0x97,0x1a}, {0x98,0x3d}, {0x99,0x5a}, {0x9a,0x1e},
  {0x9b,0x00}, {0x9c,0x25}, {0xa7,0x40}, {0xa8,0x40}, {0xa9,0x80},
  {0xaa,0x80}, {0x9e,0x81}, {0xa6,0x00}, {0x7e,0x0c}, {0x7f,0x16},
  {0x80,0x2a}, {0x81,0x4e}, {0x82,0x61}, {0x83,0x6f}, {0x84,0x7b},
  {0x85,0x86}, {0x86,0x8e}, {0x87,0x97}, {0x88,0xa4}, {0x89,0xaf},
  {0x8a,0xc5}, {0x8b,0xd7}, {0x8c,0xe8}, {0x8d,0x20}, {0x33,0x00},
  {0x22,0x99}, {0x23,0x03}, {0x4a,0x00}, {0x49,0x50}, {0x47,0x08},
  {0x4b,0x14}, {0x4c,0x17}, {0x46,0x00}, {0x0e,0x01}, {0x0c,0xD0},
  {0x29,0x50}, {0x2c,0x78},   /* QVGA  */
  {0x29,0x28}, {0x2c,0x3C}    /* QQVGA */
};


static inline void cam_invalidate(uint8_t *buf, uint32_t bytes)
{
#if defined(__DCACHE_PRESENT) && (__DCACHE_PRESENT == 1U)
  SCB_InvalidateDCache_by_Addr((uint32_t *)buf, (int32_t)bytes);
#else
  (void)buf; (void)bytes;
#endif
}

OV7725_Status_t OV7725_WriteReg(uint8_t reg, uint8_t value)
{
  uint8_t buf[2] = { reg, value };

  if (cam_cfg.hi2c == NULL) { return OV7725_ERR_PARAM; }

  if (HAL_I2C_Master_Transmit(cam_cfg.hi2c, OV7725_SCCB_ADDR, buf, 2, 100) != HAL_OK)
  {
    return OV7725_ERR_I2C;
  }
  return OV7725_OK;
}

OV7725_Status_t OV7725_ReadReg(uint8_t reg, uint8_t *value)
{
  if ((cam_cfg.hi2c == NULL) || (value == NULL)) { return OV7725_ERR_PARAM; }

  if (HAL_I2C_Master_Transmit(cam_cfg.hi2c, OV7725_SCCB_ADDR, &reg, 1, 100) != HAL_OK)
  {
    return OV7725_ERR_I2C;
  }
  /* Sensor needs a moment between the address phase and the data phase. */
  HAL_Delay(1);

  if (HAL_I2C_Master_Receive(cam_cfg.hi2c, OV7725_SCCB_ADDR, value, 1, 100) != HAL_OK)
  {
    return OV7725_ERR_I2C;
  }
  return OV7725_OK;
}

OV7725_Status_t OV7725_Probe(void)
{
  uint8_t pid = 0, ver = 0;
  OV7725_Status_t st;

  st = OV7725_ReadReg(0x0A, &pid);
  if (st != OV7725_OK) { return st; }

  st = OV7725_ReadReg(0x0B, &ver);
  if (st != OV7725_OK) { return st; }

  if ((pid != OV7725_PID_VALUE) || (ver != OV7725_VER_VALUE))
  {
    return OV7725_ERR_ID;
  }
  return OV7725_OK;
}

/* ---------------------------------------------------------------------------
 * Power-up / reset
 * ------------------------------------------------------------------------- */
static void cam_hw_reset(void)
{
  /* PWDN is active HIGH on the OV7725: drive it low to bring the part up. */
  if (cam_cfg.pwdn_port != NULL)
  {
    HAL_GPIO_WritePin(cam_cfg.pwdn_port, cam_cfg.pwdn_pin, GPIO_PIN_RESET);
    HAL_Delay(5);
  }

  /* RESET is active LOW. */
  if (cam_cfg.rst_port != NULL)
  {
    HAL_GPIO_WritePin(cam_cfg.rst_port, cam_cfg.rst_pin, GPIO_PIN_RESET);
    HAL_Delay(5);
    HAL_GPIO_WritePin(cam_cfg.rst_port, cam_cfg.rst_pin, GPIO_PIN_SET);
  }

  /* Sensor needs time on a stable XCLK before it will answer SCCB. */
  HAL_Delay(20);
}

/* ---------------------------------------------------------------------------
 * Init
 * ------------------------------------------------------------------------- */
OV7725_Status_t OV7725_Init(const OV7725_Config_t *cfg, OV7725_Resolution_t res)
{
  OV7725_Status_t st;
  uint32_t i;
  uint32_t reg_count;

  if ((cfg == NULL) || (cfg->hdcmi == NULL) || (cfg->hi2c == NULL))
  {
    return OV7725_ERR_PARAM;
  }

  cam_cfg = *cfg;
  cam_res = res;

  if (res == OV7725_RES_QQVGA)
  {
    cam_width       = OV7725_QQVGA_WIDTH;
    cam_height      = OV7725_QQVGA_HEIGHT;
    cam_frame_bytes = OV7725_QQVGA_BYTES;
  }
  else
  {
    cam_width       = OV7725_QVGA_WIDTH;
    cam_height      = OV7725_QVGA_HEIGHT;
    cam_frame_bytes = OV7725_QVGA_BYTES;
  }

   if (cam_frame_bytes > OV7725_MAX_FRAME_BYTES)
  {
    return OV7725_ERR_PARAM;
  }

  if (cam_cfg.htim_xclk != NULL)
  {
    if (HAL_TIM_PWM_Start(cam_cfg.htim_xclk, cam_cfg.xclk_channel) != HAL_OK)
    {
      return OV7725_ERR_PARAM;
    }
  }

  cam_hw_reset();

  /* Software reset */
  st = OV7725_WriteReg(0x12, 0x80);
  if (st != OV7725_OK) { return st; }
  HAL_Delay(50);

  st = OV7725_Probe();
  if (st != OV7725_OK) { return st; }

  reg_count = OV7725_REG_NUM - 2U;

  for (i = 0; i < reg_count; i++)
  {
    st = OV7725_WriteReg(OV7725_Reg[i][0], OV7725_Reg[i][1]);
    if (st != OV7725_OK) { return st; }
    HAL_Delay(2);
  }

  if (res == OV7725_RES_QQVGA)
  {
    st = OV7725_WriteReg(OV7725_Reg[OV7725_REG_NUM - 2U][0],
                         OV7725_Reg[OV7725_REG_NUM - 2U][1]);
    if (st != OV7725_OK) { return st; }
    HAL_Delay(2);

    st = OV7725_WriteReg(OV7725_Reg[OV7725_REG_NUM - 1U][0],
                         OV7725_Reg[OV7725_REG_NUM - 1U][1]);
    if (st != OV7725_OK) { return st; }
  }

  HAL_Delay(100);

  buf_free[0]     = true;
  buf_free[1]     = true;
  active_buf      = 0;
  frame_ready     = false;
  capture_running = false;
  continuous_mode = false;
  dropped_frames  = 0;
  error_count     = 0;
  cam_ready       = true;

  return OV7725_OK;
}


static OV7725_Status_t cam_start_dma(uint8_t buf_index)
{
  uint32_t words = cam_frame_bytes / 4U;

  if (HAL_DCMI_Start_DMA(cam_cfg.hdcmi,
                         DCMI_MODE_SNAPSHOT,
                         (uint32_t)camera_buffer[buf_index],
                         words) != HAL_OK)
  {
    return OV7725_ERR_DCMI;
  }
  return OV7725_OK;
}

OV7725_Status_t OV7725_CaptureSnapshot(uint8_t **frame, uint32_t timeout_ms)
{
  uint32_t start;
  OV7725_Status_t st;

  if (!cam_ready || (frame == NULL)) { return OV7725_ERR_PARAM; }
  if (capture_running)               { return OV7725_ERR_BUSY;  }

  *frame          = NULL;
  active_buf      = 0;
  buf_free[0]     = false;
  frame_ready     = false;
  continuous_mode = false;
  capture_running = true;



    ov_dbg_cr = 0; ov_dbg_risr = 0; ov_dbg_dmasr = 0; ov_dbg_ndtr = 0;

  st = cam_start_dma(0);
  ov_dbg_hal = (uint32_t)cam_cfg.hdcmi->State;

  if (st != OV7725_OK)
  {
    capture_running = false;
    buf_free[0]     = true;
    return st;
  }

  start = HAL_GetTick();
  while (!frame_ready)
  {
    ov_dbg_cr    |= DCMI->CR;
    ov_dbg_risr  |= DCMI->RISR;
    ov_dbg_dmasr |= DMA1_Stream0->CR;
    ov_dbg_ndtr   = DMA1_Stream0->NDTR;
    ov_dbg_lisr |= DMA1->LISR;
    if ((HAL_GetTick() - start) > timeout_ms)
    {
      (void)HAL_DCMI_Stop(cam_cfg.hdcmi);
      capture_running = false;
      buf_free[0]     = true;
      return OV7725_ERR_TIMEOUT;
    }
  }

  capture_running = false;
  *frame = camera_buffer[0];
  return OV7725_OK;
}

OV7725_Status_t OV7725_StartContinuous(OV7725_FrameCallback_t cb)
{
  OV7725_Status_t st;

  if (!cam_ready || (cb == NULL)) { return OV7725_ERR_PARAM; }
  if (capture_running)            { return OV7725_ERR_BUSY;  }

  frame_cb        = cb;
  active_buf      = 0;
  buf_free[0]     = false;
  buf_free[1]     = true;
  continuous_mode = true;
  capture_running = true;

  st = cam_start_dma(active_buf);
  if (st != OV7725_OK)
  {
    continuous_mode = false;
    capture_running = false;
    buf_free[0]     = true;
  }
  return st;
}

OV7725_Status_t OV7725_Stop(void)
{
  if (!cam_ready) { return OV7725_ERR_PARAM; }

  continuous_mode = false;
  capture_running = false;
  (void)HAL_DCMI_Stop(cam_cfg.hdcmi);

  buf_free[0] = true;
  buf_free[1] = true;
  return OV7725_OK;
}

void OV7725_ReleaseFrame(uint8_t *frame)
{
  uint8_t i;

  for (i = 0; i < OV7725_BUFFER_COUNT; i++)
  {
    if (frame == camera_buffer[i])
    {
      buf_free[i] = true;

      /* If capture stalled because both buffers were held, resume now.
         Called from task context, so restarting DMA here is safe. */
      if (continuous_mode && !capture_running)
      {
        active_buf      = i;
        buf_free[i]     = false;
        capture_running = true;

        if (cam_start_dma(active_buf) != OV7725_OK)
        {
          capture_running = false;
          buf_free[i]     = true;
          error_count++;
        }
      }
      return;
    }
  }
}

void HAL_DCMI_FrameEventCallback(DCMI_HandleTypeDef *hdcmi)
{
  uint8_t done;
  uint8_t next;

  if (hdcmi != cam_cfg.hdcmi) { return; }

  done = active_buf;

  cam_invalidate(camera_buffer[done], cam_frame_bytes);

  if (!continuous_mode)
  {
    /* Snapshot: hand the buffer to the waiting caller and stop. */
    capture_running = false;
    frame_ready     = true;
    return;
  }


  next = (done + 1U) % OV7725_BUFFER_COUNT;

  if (buf_free[next])
  {
    active_buf      = next;
    buf_free[next]  = false;

    if (cam_start_dma(next) != OV7725_OK)
    {
      capture_running = false;
      buf_free[next]  = true;
      error_count++;
    }
  }
  else
  {
    capture_running = false;
    dropped_frames++;
  }

  if (frame_cb != NULL)
  {
    frame_cb(camera_buffer[done], cam_frame_bytes);
  }
  else
  {
    OV7725_ReleaseFrame(camera_buffer[done]);
  }
}

void HAL_DCMI_ErrorCallback(DCMI_HandleTypeDef *hdcmi)
{
  if (hdcmi != cam_cfg.hdcmi) { return; }

  error_count++;
  capture_running = false;
}

/* ---------------------------------------------------------------------------
 * Introspection
 * ------------------------------------------------------------------------- */
uint32_t OV7725_GetFrameBytes(void)    { return cam_frame_bytes; }
uint16_t OV7725_GetWidth(void)         { return cam_width;       }
uint16_t OV7725_GetHeight(void)        { return cam_height;      }
uint32_t OV7725_GetDroppedFrames(void) { return dropped_frames;  }
uint32_t OV7725_GetErrorCount(void)    { return error_count;     }