from pathlib import Path

p = Path("/home/tyts/ra2yrcpp/src/commands_game.cpp")
text = p.read_text()
old = """  } catch (const std::exception& e) {
    dprintf("fastcmd error op={} action={} object={}: {}",
            cmd.op, cmd.action, cmd.arg0, e.what());
    return 90;
  } catch (...) {
    dprintf("fastcmd unknown error op={} action={} object={}",
            cmd.op, cmd.action, cmd.arg0);
    return 91;
  }
"""
new = """  } catch (const std::exception& e) {
    const std::string what(e.what());
    if (what.find("illegal mission") != std::string::npos) {
      return 92;
    }
    if (what.find("invalid cell") != std::string::npos) {
      return 93;
    }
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
print("CMDERR2_PATCH_OK")
