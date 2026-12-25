import java.io.ByteArrayOutputStream;
import java.io.PrintStream;
import java.net.URL;
import java.net.URLClassLoader;
import java.nio.file.Files;
import java.nio.file.Path;

/**
 * Runs Kick Assembler on {@code src.asm} of each directory named in a list file, one JVM for all.
 * Usage: {@code java KickBatch.java KickAss.jar list.txt [option...]}; each directory gets the
 * console output as {@code log} and the exit code as {@code rc}. A class loader per program keeps
 * the assembler's static state apart.
 */
public class KickBatch {
  public static void main(String[] args) throws Exception {
    URL[] jar = {Path.of(args[0]).toUri().toURL()};
    PrintStream console = System.out;
    for (String dir : Files.readAllLines(Path.of(args[1]))) {
      String[] options = new String[args.length - 1];
      options[0] = dir + "/src.asm";
      System.arraycopy(args, 2, options, 1, args.length - 2);
      ByteArrayOutputStream log = new ByteArrayOutputStream();
      System.setOut(new PrintStream(log, true));
      Object rc;
      try (URLClassLoader loader = new URLClassLoader(jar)) {
        Class<?> main = loader.loadClass("kickass.KickAssembler");
        rc = main.getMethod("main2", String[].class).invoke(null, (Object) options);
      } catch (java.lang.reflect.InvocationTargetException e) {
        rc = "crash " + e.getCause();
      }
      Files.write(Path.of(dir, "log"), log.toByteArray());
      Files.writeString(Path.of(dir, "rc"), String.valueOf(rc));
      console.println(dir);
    }
  }
}
