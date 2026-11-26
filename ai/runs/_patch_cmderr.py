from pathlib import Path

p = Path("/home/tyts/ra2yrcpp/src/commands_game.cpp")
text = p.read_text()
old = """  } catch (const std::exception&) {
    return 90;
  } catch (...) {
    return 91;
  }
"""
new = """  } catch (const std::exception& e) {
    dprintf("fastcmd error op={} action={} object={}: {}",
            cmd.op, cmd.action, cmd.arg0, e.what());
    return 90;
  } catch (...) {
    dprintf("fastcmd unknown error op={} action={} object={}",
            cmd.op, cmd.action, cmd.arg0);
    return 91;
  }
"""
if text.count(old) != 1:
    raise SystemExit(f"anchor count={text.count(old)}")
p.write_text(text.replace(old, new, 1))
print("CMDERR_PATCH_OK")
