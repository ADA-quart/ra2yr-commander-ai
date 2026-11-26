from pathlib import Path

p = Path("/home/tyts/ra2yrcpp/src/hooks_yr.cpp")
text = p.read_text()

old = """  auto* h = reinterpret_cast<u32*>(g_fb_view);
  auto* seq = h;
  *seq += 1U;  // odd = map table write in progress
  unsigned char* table = g_fb_view + FB_MAP_OFFSET;
"""
new = """  auto* h = reinterpret_cast<u32*>(g_fb_view);
  // The map table has its own busy bit so a 512x512 refresh never stalls the
  // 63 Hz object snapshot seqlock.
  h[15] = h[15] | 0x80000000U;
  unsigned char* table = g_fb_view + FB_MAP_OFFSET;
"""
if text.count(old) != 1:
    raise SystemExit(f"anchor1 count={text.count(old)}")
text = text.replace(old, new, 1)

old = """  g_fb_map_width = static_cast<unsigned>(width);
  g_fb_map_height = static_cast<unsigned>(height);
  g_fb_map_seq = (g_fb_map_seq + 1U) & 0xFFFU;
  h[15] = (g_fb_map_width & 0x3FFU) |
          ((g_fb_map_height & 0x3FFU) << 10U) |
          (g_fb_map_seq << 20U);
  *seq += 1U;  // even = map table stable
}
"""
new = """  g_fb_map_width = static_cast<unsigned>(width);
  g_fb_map_height = static_cast<unsigned>(height);
  g_fb_map_seq = (g_fb_map_seq + 1U) & 0x7FFU;
  h[15] = (g_fb_map_width & 0x3FFU) |
          ((g_fb_map_height & 0x3FFU) << 10U) |
          (g_fb_map_seq << 20U);
}
"""
if text.count(old) != 1:
    raise SystemExit(f"anchor2 count={text.count(old)}")
text = text.replace(old, new, 1)
p.write_text(text)
print("FASTMAP_PATCH2_OK")
